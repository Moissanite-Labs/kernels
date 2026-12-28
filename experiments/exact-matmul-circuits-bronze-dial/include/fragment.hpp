#pragma once
#ifdef __CUDACC__
#define DIAL44_HD __host__ __device__
#else
#define DIAL44_HD
#endif
namespace frag44 {
// m16n8k32 row.col.s32.s8.s8.s32, one 32-bit register at a time.
DIAL44_HD inline unsigned aRow(unsigned lane,unsigned reg){return lane/4+8*(reg%2);}
DIAL44_HD inline unsigned aWord(unsigned lane,unsigned reg){return lane%4+4*(reg/2);}
DIAL44_HD inline unsigned bRow(unsigned lane,unsigned byte){return 4*(lane%4)+byte%4+16*(byte/4);}
DIAL44_HD inline unsigned bCol(unsigned lane){return lane/4;}
DIAL44_HD inline unsigned cRow(unsigned lane,unsigned reg){return lane/4+8*(reg/2);}
DIAL44_HD inline unsigned cCol(unsigned lane,unsigned reg){return 2*(lane%4)+reg%2;}
}
#undef DIAL44_HD
