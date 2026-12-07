#ifndef NEURALNET_NNINPUTS_H_
#define NEURALNET_NNINPUTS_H_

#include <memory>

#include "../core/global.h"
#include "../core/hash.h"
#include "../core/rand.h"
#include "../game/board.h"
#include "../game/boardhistory.h"
#include "../game/rules.h"
#include "../game/gamelogic.h"

namespace NNPos {
  constexpr int MAX_BOARD_LEN = Board::MAX_LEN;
  constexpr int MAX_BOARD_AREA = MAX_BOARD_LEN * MAX_BOARD_LEN;
  //Policy output adds +1 for the pass move
  constexpr int MAX_NN_POLICY_SIZE = MAX_BOARD_AREA + 1;
  // Extra score distribution radius, used for writing score in data rows and for the neural net score belief output
  constexpr int EXTRA_SCORE_DISTR_RADIUS = 60;

  int xyToPos(int x, int y, int nnXLen);
  int locToPos(Loc loc, int boardXSize, int nnXLen, int nnYLen);
  Loc posToLoc(int pos, int boardXSize, int boardYSize, int nnXLen, int nnYLen);
  bool isPassPos(int pos, int nnXLen, int nnYLen);
  int getPolicySize(int nnXLen, int nnYLen);
}

namespace NNInputs {
  constexpr int SYMMETRY_NOTSPECIFIED = -1;
  constexpr int SYMMETRY_ALL = -2;
}

struct MiscNNInputParams {
  double noResultUtilityForWhite = 0.0;
  //todo£ºnoResultUtilityReduce
  double playoutDoublingAdvantage = 0.0;
  float nnPolicyTemperature = 1.0f;

  bool useVCFInput = true;
  bool useForbiddenInput = true;
  double fourAttackPolicyReduce = 0.0;
  bool useHistoryInput = true;

  GameLogic::ResultsBeforeNN resultsBeforeNN = GameLogic::ResultsBeforeNN();

  // If no symmetry is specified, it will use default or random based on config, unless node is already cached.
  int symmetry = NNInputs::SYMMETRY_NOTSPECIFIED;

  static const Hash128 ZOBRIST_PLAYOUT_DOUBLINGS;
  static const Hash128 ZOBRIST_NN_POLICY_TEMP;
  static const Hash128 ZOBRIST_NO_RESULT_UTILITY;
  static const Hash128 ZOBRIST_USE_VCF;
  static const Hash128 ZOBRIST_USE_FORBIDDEN_FEATURE;
  static const Hash128 ZOBRIST_FOUR_POLICY_REDUCE_BASE;
  static const Hash128 ZOBRIST_USE_HISTORY_FEATURE;
};

namespace NNInputs {

  //2021
  const int NUM_FEATURES_SPATIAL_V7 = 22;
  const int NUM_FEATURES_GLOBAL_V7 = 19;

  //2022 multi-rules, vcn,fpw,mm
  const int NUM_FEATURES_SPATIAL_V101 = 22;
  const int NUM_FEATURES_GLOBAL_V101 = 39;

  //2024 nnue
  const int NUM_FEATURES_SPATIAL_V102 = 32;
  const int NUM_FEATURES_GLOBAL_V102 = 64;

  Hash128 getHash(
    const Board& board, const BoardHistory& boardHistory, Player nextPlayer,
    const MiscNNInputParams& nnInputParams
  );

  void fillRowV7(
    const Board& board, const BoardHistory& boardHistory, Player nextPlayer,
    const MiscNNInputParams& nnInputParams, int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
  );
  
  void fillRowV101(
    const Board& board, const BoardHistory& boardHistory, Player nextPlayer,
    const MiscNNInputParams& nnInputParams, int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
  );
  
  void fillRowV102(
    const Board& board, const BoardHistory& boardHistory, Player nextPlayer,
    const MiscNNInputParams& nnInputParams, int nnXLen, int nnYLen, bool useNHWC, float* rowBin, float* rowGlobal
  );
}

struct NNOutput {
  static inline uint8_t policyQuant(float p) {
    if(p < 0)
      return 0;
    int32_t t = int32_t(p * 32768.0);
    if(t >= (1 << 15))
      return 255;

    if(t >= (1 << 14))  // 1
      return 7 * 32 + (t - (1 << 14)) / (1 << 9);
    else if(t >= (1 << 13))  // 1/2
      return 6 * 32 + (t - (1 << 13)) / (1 << 8);
    else if(t >= (1 << 12))  // 1/4
      return 5 * 32 + (t - (1 << 12)) / (1 << 7);
    else if(t >= (1 << 11))  // 1/8
      return 4 * 32 + (t - (1 << 11)) / (1 << 6);
    else if(t >= (1 << 10))  // 1/16
      return 7 * 16 + (t - (1 << 10)) / (1 << 6);
    else if(t >= (1 << 9))  // 1/32
      return 6 * 16 + (t - (1 << 9)) / (1 << 5);
    else if(t >= (1 << 8))  // 1/64
      return 5 * 16 + (t - (1 << 8)) / (1 << 4);
    else if(t >= (1 << 7))  // 1/128
      return 4 * 16 + (t - (1 << 7)) / (1 << 3);
    else if(t >= (1 << 6))  // 1/512~1/256
      return 3 * 16 + (t - (1 << 6)) / (1 << 2);
    else if(t >= (15 << 1))  // 15/16384~1/512
      return 31 + (t - (15 << 1)) / (1 << 1);
    else  // <15/16384
      return 1 + t;
    // min=1/32768
  }

  static inline float policyDequant(uint8_t t) {
    static constexpr float LUT[256] = {
      -1.0f, 1.0f/65536.0f, 3.0f/65536.0f, 5.0f/65536.0f, 7.0f/65536.0f, 9.0f/65536.0f, 11.0f/65536.0f, 13.0f/65536.0f,
      15.0f/65536.0f, 17.0f/65536.0f, 19.0f/65536.0f, 21.0f/65536.0f, 23.0f/65536.0f, 25.0f/65536.0f, 27.0f/65536.0f, 29.0f/65536.0f,
      31.0f/65536.0f, 33.0f/65536.0f, 35.0f/65536.0f, 37.0f/65536.0f, 39.0f/65536.0f, 41.0f/65536.0f, 43.0f/65536.0f, 45.0f/65536.0f,
      47.0f/65536.0f, 49.0f/65536.0f, 51.0f/65536.0f, 53.0f/65536.0f, 55.0f/65536.0f, 57.0f/65536.0f, 59.0f/65536.0f, 62.0f/65536.0f,
      66.0f/65536.0f, 70.0f/65536.0f, 74.0f/65536.0f, 78.0f/65536.0f, 82.0f/65536.0f, 86.0f/65536.0f, 90.0f/65536.0f, 94.0f/65536.0f,
      98.0f/65536.0f, 102.0f/65536.0f, 106.0f/65536.0f, 110.0f/65536.0f, 114.0f/65536.0f, 118.0f/65536.0f, 122.0f/65536.0f, 126.0f/65536.0f,
      132.0f/65536.0f, 140.0f/65536.0f, 148.0f/65536.0f, 156.0f/65536.0f, 164.0f/65536.0f, 172.0f/65536.0f, 180.0f/65536.0f, 188.0f/65536.0f,
      196.0f/65536.0f, 204.0f/65536.0f, 212.0f/65536.0f, 220.0f/65536.0f, 228.0f/65536.0f, 236.0f/65536.0f, 244.0f/65536.0f, 252.0f/65536.0f,
      264.0f/65536.0f, 280.0f/65536.0f, 296.0f/65536.0f, 312.0f/65536.0f, 328.0f/65536.0f, 344.0f/65536.0f, 360.0f/65536.0f, 376.0f/65536.0f,
      392.0f/65536.0f, 408.0f/65536.0f, 424.0f/65536.0f, 440.0f/65536.0f, 456.0f/65536.0f, 472.0f/65536.0f, 488.0f/65536.0f, 504.0f/65536.0f,
      528.0f/65536.0f, 560.0f/65536.0f, 592.0f/65536.0f, 624.0f/65536.0f, 656.0f/65536.0f, 688.0f/65536.0f, 720.0f/65536.0f, 752.0f/65536.0f,
      784.0f/65536.0f, 816.0f/65536.0f, 848.0f/65536.0f, 880.0f/65536.0f, 912.0f/65536.0f, 944.0f/65536.0f, 976.0f/65536.0f, 1008.0f/65536.0f,
      1056.0f/65536.0f, 1120.0f/65536.0f, 1184.0f/65536.0f, 1248.0f/65536.0f, 1312.0f/65536.0f, 1376.0f/65536.0f, 1440.0f/65536.0f, 1504.0f/65536.0f,
      1568.0f/65536.0f, 1632.0f/65536.0f, 1696.0f/65536.0f, 1760.0f/65536.0f, 1824.0f/65536.0f, 1888.0f/65536.0f, 1952.0f/65536.0f, 2016.0f/65536.0f,
      2112.0f/65536.0f, 2240.0f/65536.0f, 2368.0f/65536.0f, 2496.0f/65536.0f, 2624.0f/65536.0f, 2752.0f/65536.0f, 2880.0f/65536.0f, 3008.0f/65536.0f,
      3136.0f/65536.0f, 3264.0f/65536.0f, 3392.0f/65536.0f, 3520.0f/65536.0f, 3648.0f/65536.0f, 3776.0f/65536.0f, 3904.0f/65536.0f, 4032.0f/65536.0f,
      4160.0f/65536.0f, 4288.0f/65536.0f, 4416.0f/65536.0f, 4544.0f/65536.0f, 4672.0f/65536.0f, 4800.0f/65536.0f, 4928.0f/65536.0f, 5056.0f/65536.0f,
      5184.0f/65536.0f, 5312.0f/65536.0f, 5440.0f/65536.0f, 5568.0f/65536.0f, 5696.0f/65536.0f, 5824.0f/65536.0f, 5952.0f/65536.0f, 6080.0f/65536.0f,
      6208.0f/65536.0f, 6336.0f/65536.0f, 6464.0f/65536.0f, 6592.0f/65536.0f, 6720.0f/65536.0f, 6848.0f/65536.0f, 6976.0f/65536.0f, 7104.0f/65536.0f,
      7232.0f/65536.0f, 7360.0f/65536.0f, 7488.0f/65536.0f, 7616.0f/65536.0f, 7744.0f/65536.0f, 7872.0f/65536.0f, 8000.0f/65536.0f, 8128.0f/65536.0f,
      8320.0f/65536.0f, 8576.0f/65536.0f, 8832.0f/65536.0f, 9088.0f/65536.0f, 9344.0f/65536.0f, 9600.0f/65536.0f, 9856.0f/65536.0f, 10112.0f/65536.0f,
      10368.0f/65536.0f, 10624.0f/65536.0f, 10880.0f/65536.0f, 11136.0f/65536.0f, 11392.0f/65536.0f, 11648.0f/65536.0f, 11904.0f/65536.0f, 12160.0f/65536.0f,
      12416.0f/65536.0f, 12672.0f/65536.0f, 12928.0f/65536.0f, 13184.0f/65536.0f, 13440.0f/65536.0f, 13696.0f/65536.0f, 13952.0f/65536.0f, 14208.0f/65536.0f,
      14464.0f/65536.0f, 14720.0f/65536.0f, 14976.0f/65536.0f, 15232.0f/65536.0f, 15488.0f/65536.0f, 15744.0f/65536.0f, 16000.0f/65536.0f, 16256.0f/65536.0f,
      16640.0f/65536.0f, 17152.0f/65536.0f, 17664.0f/65536.0f, 18176.0f/65536.0f, 18688.0f/65536.0f, 19200.0f/65536.0f, 19712.0f/65536.0f, 20224.0f/65536.0f,
      20736.0f/65536.0f, 21248.0f/65536.0f, 21760.0f/65536.0f, 22272.0f/65536.0f, 22784.0f/65536.0f, 23296.0f/65536.0f, 23808.0f/65536.0f, 24320.0f/65536.0f,
      24832.0f/65536.0f, 25344.0f/65536.0f, 25856.0f/65536.0f, 26368.0f/65536.0f, 26880.0f/65536.0f, 27392.0f/65536.0f, 27904.0f/65536.0f, 28416.0f/65536.0f,
      28928.0f/65536.0f, 29440.0f/65536.0f, 29952.0f/65536.0f, 30464.0f/65536.0f, 30976.0f/65536.0f, 31488.0f/65536.0f, 32000.0f/65536.0f, 32512.0f/65536.0f,
      33280.0f/65536.0f, 34304.0f/65536.0f, 35328.0f/65536.0f, 36352.0f/65536.0f, 37376.0f/65536.0f, 38400.0f/65536.0f, 39424.0f/65536.0f, 40448.0f/65536.0f,
      41472.0f/65536.0f, 42496.0f/65536.0f, 43520.0f/65536.0f, 44544.0f/65536.0f, 45568.0f/65536.0f, 46592.0f/65536.0f, 47616.0f/65536.0f, 48640.0f/65536.0f,
      49664.0f/65536.0f, 50688.0f/65536.0f, 51712.0f/65536.0f, 52736.0f/65536.0f, 53760.0f/65536.0f, 54784.0f/65536.0f, 55808.0f/65536.0f, 56832.0f/65536.0f,
      57856.0f/65536.0f, 58880.0f/65536.0f, 59904.0f/65536.0f, 60928.0f/65536.0f, 61952.0f/65536.0f, 62976.0f/65536.0f, 64000.0f/65536.0f, 65024.0f/65536.0f
    };
    return LUT[t];
  }

  Hash128 nnHash; //NNInputs - getHash

  //Initially from the perspective of the player to move at the time of the eval, fixed up later in nnEval.cpp
  //to be the value from white's perspective.
  //These three are categorial probabilities for each outcome.
  float whiteWinProb;
  float whiteLossProb;
  float whiteNoResultProb;

  //Expected arrival time of remaining game variance, in turns, weighted by variance, only when modelVersion >= 9
  float varTimeLeft;
  //A metric indicating the "typical" error in the winloss value or the score that the net expects, relative to the
  //short-term future MCTS value.
  float shorttermWinlossError;

  //Indexed by pos rather than loc
  //Values in here will be set to negative for illegal moves, including superko
  int8_t policyProbsQuantized[NNPos::MAX_NN_POLICY_SIZE];

  int nnXLen;
  int nnYLen;

  //If not NULL, then contains policy with dirichlet noise or any other noise adjustments for this node
  float* noisedPolicyProbs;

  NNOutput(); //Does NOT initialize values
  NNOutput(const NNOutput& other);
  ~NNOutput();

  //Averages the others. Others must be nonempty and share the same nnHash (i.e. be for the same board, except if somehow the hash collides)
  //Does NOT carry over noisedPolicyProbs.
  NNOutput(const std::vector<std::shared_ptr<NNOutput>>& others);

  NNOutput& operator=(const NNOutput&);

  inline float getPolicyProb(int pos) const { return policyDequant(policyProbsQuantized[pos]); }
  inline float getPolicyProbMaybeNoised(int pos) const { return noisedPolicyProbs != NULL ? noisedPolicyProbs[pos] : policyDequant(policyProbsQuantized[pos]); }
  void debugPrint(std::ostream& out, const Board& board);
  inline int getPos(Loc loc, const Board& board) const { return NNPos::locToPos(loc, board.x_size, nnXLen, nnYLen ); }

};

namespace SymmetryHelpers {
  //A symmetry is 3 bits flipY(bit 0), flipX(bit 1), transpose(bit 2). They are applied in that order.
  //The first four symmetries only reflect, and do not transpose X and Y.
  constexpr int NUM_SYMMETRIES = 8;
  constexpr int NUM_SYMMETRIES_WITHOUT_TRANSPOSE = 4;

  //These two IGNORE transpose if hSize and wSize do not match. So non-square transposes are disallowed.
  //copyOutputsWithSymmetry performs the inverse of symmetry.
  void copyInputsWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int cSize, bool useNHWC, int symmetry);
  void copyOutputsWithSymmetry(const float* src, float* dst, int nSize, int hSize, int wSize, int symmetry);

  //Applies a symmetry to a location
  Loc getSymLoc(int x, int y, const Board& board, int symmetry);
  Loc getSymLoc(Loc loc, const Board& board, int symmetry);
  Loc getSymLoc(int x, int y, int xSize, int ySize, int symmetry);
  Loc getSymLoc(Loc loc, int xSize, int ySize, int symmetry);

  //Applies a symmetry to a board
  Board getSymBoard(const Board& board, int symmetry);

  //Get the inverse of the specified symmetry
  int invert(int symmetry);
  //Get the symmetry equivalent to first applying firstSymmetry and then applying nextSymmetry.
  int compose(int firstSymmetry, int nextSymmetry);
  int compose(int firstSymmetry, int nextSymmetry, int nextNextSymmetry);

  inline bool isTranspose(int symmetry) { return (symmetry & 0x4) != 0; }
  inline bool isFlipX(int symmetry) { return (symmetry & 0x2) != 0; }
  inline bool isFlipY(int symmetry) { return (symmetry & 0x1) != 0; }

  //Fill isSymDupLoc with true on all but one copy of each symmetrically equivalent move, and false everywhere else.
  //isSymDupLocs should be an array of size Board::MAX_ARR_SIZE
  //If onlySymmetries is not NULL, will only consider the symmetries specified there.
  //validSymmetries will be filled with all symmetries of the current board, including using history for checking ko/superko and some encore-related state.
  //This implementation is dependent on specific order of the symmetries (i.e. transpose is coded as 0x4)
  //Will pretend moves that have a nonzero value in avoidMoves do not exist.
  void markDuplicateMoveLocs(
    const Board& board,
    const BoardHistory& hist,
    const std::vector<int>* onlySymmetries,
    const std::vector<int>& avoidMoves,
    bool* isSymDupLoc,
    std::vector<int>& validSymmetries
  );

// For each symmetry, return a metric about the "amount" of difference that board would have with other
// if symmetry were applied to board.
  void getSymmetryDifferences(
    const Board& board, const Board& other, double maxDifferenceToReport, double symmetryDifferences[NUM_SYMMETRIES]
  );
}

//Utility functions for computing the "scoreValue", the unscaled utility of various numbers of points, prior to multiplication by
//staticScoreUtilityFactor or dynamicScoreUtilityFactor (see searchparams.h)
namespace ScoreValue {

  //The number of wins a game result should count as
  double whiteWinsOfWinner(Player winner, double noResultUtilityForWhite);

}

#endif  // NEURALNET_NNINPUTS_H_
