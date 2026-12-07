#if !defined(FORBIDDENPOINTFINDER_H_INCLUDED_)
#define FORBIDDENPOINTFINDER_H_INCLUDED_



#include <stdint.h>
#include "../core/global.h"
//#if _MSC_VER > 1000
//#pragma once

#define BLACKFIVE 24
#define WHITEFIVE 25
#define BLACKFORBIDDEN 26

class CForbiddenPointFinder
{
public:
	//int	nForbiddenPoints;
//	CPoint ptForbidden[f_boardsize * f_boardsize];

	int f_boardsize;// = 15;
private:

public:
	char cBoard[COMPILE_MAX_BOARD_LEN + 2][COMPILE_MAX_BOARD_LEN + 2];
	CForbiddenPointFinder();
	CForbiddenPointFinder(int size);
	CForbiddenPointFinder(int size, bool clearInterior);
	virtual ~CForbiddenPointFinder();

	void Clear();
	void ClearBordersOnly();
	int  AddStone(int x, int y, char cStone);
	bool isForbidden(int x, int y);
	bool isForbiddenNoNearbyCheck(int x, int y);
	// Fills y-major [y * f_boardsize + x] bytes with 0 or 1.
	// The board must already have been loaded with SetStone.
	void fillForbiddenMap(uint8_t* forbiddenMap);
	void SetStone(int x, int y, char cStone);
	//void SetStone(int x, int y, char cStone);
	bool IsFive(int x, int y, int nColor);
	bool IsOverline(int x, int y);
	bool IsFive(int x, int y, int nColor, int nDir);
	bool IsFour(int x, int y, int nColor, int nDir);
	int  IsOpenFour(int x, int y, int nColor, int nDir);
	bool IsOpenThree(int x, int y, int nColor, int nDir	);
	bool IsDoubleFour(int x, int y);
	bool IsDoubleThree(int x, int y);

	//void FindForbiddenPoints();
};
#endif // !defined(FORBIDDENPOINTFINDER_H_INCLUDED_)
