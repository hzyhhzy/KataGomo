#include "core/global.h"
#include "core/config_parser.h"
#include "core/logger.h"
#include "core/rand.h"
#include "game/board.h"
#include "game/boardhistory.h"
#include "game/rules.h"
#include "search/asyncbot.h"
#include "search/search.h"
#include "search/reportedsearchvalues.h"
#include "search/timecontrols.h"
#include "program/setup.h"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace std;

static unique_ptr<ConfigParser> g_cfg;
static unique_ptr<Logger> g_logger;
static unique_ptr<Rand> g_rand;
static NNEvaluator* g_nn = nullptr;
static AsyncBot* g_bot = nullptr;
static int g_boardSize = 15;
static vector<Loc> g_curMoves;
static Player g_curToPlay = P_BLACK;
static string g_lastError;
static char g_result[512];

static vector<string> split(const string& s, char delim) {
  vector<string> out;
  string cur;
  for(char c: s) {
    if(c == delim) { out.push_back(cur); cur.clear(); }
    else cur.push_back(c);
  }
  out.push_back(cur);
  return out;
}

static int basicRuleFromWebId(const char* ruleId) {
  string upper;
  if(ruleId != nullptr) {
    for(const char* p = ruleId; *p != '\0'; ++p) upper.push_back((char)toupper((unsigned char)*p));
  }
  if(upper == "STANDARD") return Rules::BASICRULE_STANDARD;
  if(upper == "RENJU") return Rules::BASICRULE_RENJU;
  // Swap2 / Soosorv-8 are opening protocols; until the protocol state machine is
  // implemented, they run on the freestyle battle rules.
  return Rules::BASICRULE_FREESTYLE;
}

static Loc parseCoord(const string& raw, int boardSize) {
  string s = raw;
  while(!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
  while(!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
  if(s == "pass" || s == "PASS") return Board::PASS_LOC;
  if(s.size() < 2) return Board::NULL_LOC;
  const char* letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  int x = -1;
  for(int i=0;i<26;i++) if(s[0] == letters[i] || s[0] == (char)(letters[i] + 32)) { x = i; break; }
  if(x < 0 || x >= boardSize) return Board::NULL_LOC;
  int num = atoi(s.c_str()+1);
  int y = boardSize - num;
  if(y < 0 || y >= boardSize) return Board::NULL_LOC;
  return Location::getLoc(x, y, boardSize);
}

extern "C" {

int kg_init(const char* modelPath, const char* configPath, int boardSize, int threads, const char* ruleId) {
  try {
    g_lastError.clear();
    g_boardSize = boardSize;
    Board::initHash();
    g_cfg.reset(new ConfigParser(configPath));
    g_logger.reset(new Logger(g_cfg.get()));
    g_rand.reset(new Rand());
    Rules rules = Setup::loadSingleRules(*g_cfg);
    rules.basicRule = basicRuleFromWebId(ruleId);
    SearchParams params = Setup::loadSingleParams(*g_cfg, Setup::SETUP_FOR_GTP);
    if(threads > 0) params.numThreads = threads;
    Setup::initializeSession(*g_cfg);
    const int maxConcurrentEvals = params.numThreads * 2 + 16;
    const int defaultMaxBatchSize = 16;
    g_nn = Setup::initializeNNEvaluator(
      string(modelPath), string(modelPath), "", *g_cfg, *g_logger, *g_rand,
      maxConcurrentEvals, params.numThreads, boardSize, boardSize,
      defaultMaxBatchSize, true, false, Setup::SETUP_FOR_GTP);
    string seed = Global::uint64ToString(g_rand->nextUInt64());
    g_bot = new AsyncBot(params, g_nn, g_logger.get(), seed);
    Board board(boardSize, boardSize);
    BoardHistory hist(board, P_BLACK, rules);
    g_bot->setPosition(P_BLACK, board, hist);
    return 0;
  }
  catch(const std::exception& e) {
    g_lastError = e.what();
    return 1;
  }
  catch(...) {
    g_lastError = "unknown initialization error";
    return 1;
  }
}

const char* kg_last_error() { return g_lastError.c_str(); }

void kg_reset() {
  if(g_bot == nullptr) return;
  Board board(g_boardSize, g_boardSize);
  BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
  g_bot->setPosition(P_BLACK, board, hist);
  g_curMoves.clear();
  g_curToPlay = P_BLACK;
}


void kg_ponder() {
  if(g_bot != nullptr) g_bot->ponder();
}

const char* kg_genmove(const char* movesCsv, int pla, double seconds, int applyMove) {
  try {
    if(g_bot == nullptr) { snprintf(g_result, sizeof(g_result), "{\"error\":\"not initialized\"}"); return g_result; }
    g_bot->stopAndWait();
    string moves = movesCsv ? movesCsv : "";
    vector<Loc> target;
    for(const string& raw: split(moves, ',')) {
      if(raw.empty()) continue;
      Loc loc = parseCoord(raw, g_boardSize);
      if(loc == Board::NULL_LOC) continue;
      target.push_back(loc);
    }
    (void)pla;
    size_t common = 0;
    while(common < g_curMoves.size() && common < target.size() && g_curMoves[common] == target[common]) common++;
    if(common < g_curMoves.size()) {
      Board board(g_boardSize, g_boardSize);
      BoardHistory hist(board, P_BLACK, g_bot->getRootHist().rules);
      g_bot->setPosition(P_BLACK, board, hist);
      g_curMoves.clear();
      g_curToPlay = P_BLACK;
    }
    for(size_t i=g_curMoves.size(); i<target.size(); i++) {
      if(!g_bot->isLegalStrict(target[i], g_curToPlay) || !g_bot->makeMove(target[i], g_curToPlay)) {
        snprintf(g_result, sizeof(g_result), "{\"error\":\"illegal move\"}");
        return g_result;
      }
      g_curMoves.push_back(target[i]);
      g_curToPlay = g_curToPlay == P_BLACK ? P_WHITE : P_BLACK;
    }
    Player p = g_curToPlay;
    TimeControls tc = TimeControls::absoluteTime(seconds > 0 ? seconds : 3.0);
    Loc move = g_bot->genMoveSynchronous(p, tc, 1.0);
    const Search* search = g_bot->getSearch();
    int64_t visits = search ? search->getRootVisits() : 0;
    ReportedSearchValues values;
    bool haveValues = search && search->getRootValues(values);
    string coord = Location::toString(move, g_bot->getRootBoard());
    snprintf(g_result, sizeof(g_result),
      "{\"move\":\"%s\",\"visits\":%lld,\"win\":%.6f,\"loss\":%.6f,\"noResult\":%.6f}",
      coord.c_str(), (long long)visits,
      haveValues ? values.winValue : 0.0,
      haveValues ? values.lossValue : 0.0,
      haveValues ? values.noResultValue : 0.0);
    if(applyMove && move != Board::NULL_LOC) {
      if(g_bot->makeMove(move, p)) {
        g_curMoves.push_back(move);
        g_curToPlay = getOpp(p);
        g_bot->ponder();
      }
    }
    return g_result;
  }
  catch(const std::exception& e) {
    snprintf(g_result, sizeof(g_result), "{\"error\":\"%s\"}", e.what());
    return g_result;
  }
  catch(...) {
    snprintf(g_result, sizeof(g_result), "{\"error\":\"search failed\"}");
    return g_result;
  }
}

void kg_free() {
  delete g_bot; g_bot = nullptr;
  delete g_nn; g_nn = nullptr;
  g_logger.reset();
  g_cfg.reset();
  g_rand.reset();
}

}
