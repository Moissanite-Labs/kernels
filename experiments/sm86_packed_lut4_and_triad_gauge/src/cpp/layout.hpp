#pragma once
// One word is four bytes. Each tile is exactly 32 rows by W words.
// A warp writes a row panel and later reads a column. No row padding.
namespace staging {
#ifdef __CUDACC__
#define TILE_FN __host__ __device__
#else
#define TILE_FN
#endif
TILE_FN constexpr unsigned phase(unsigned t) {
    // gcd(U_14, U_13-1) = gcd(377,232) = 29 for U_{n+2}=U_{n+1}+U_n.
    return ((t%29u)*32u)/29u;
}
TILE_FN constexpr std::size_t address(unsigned width, unsigned row, unsigned col, unsigned tile) {
    // XOR has a fixed panel base for each row of a power-of-two tile.
    if ((width & (width-1))==0 && width>=32)
        return std::size_t(row)*width + (col ^ row);
    // For a partial panel give each logical column its own complete bank
    // set. The odd multiplier makes all 32 row residues distinct.
    return 32ull*col + ((col + 13ull*row + phase(tile)) & 31);
}
#undef TILE_FN
} // namespace staging
