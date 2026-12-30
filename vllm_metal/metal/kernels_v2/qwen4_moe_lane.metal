// SPDX-License-Identifier: Apache-2.0
// In each tile the four channels y to y+3 travel together.
template<int K>
METAL_FUNC uint lane_meta(uint n, uint k) {
    uint y = n/4;
    return (y*(K/64)+k/64)*4 + n%4;
}

template<int K>
METAL_FUNC ushort lane_run(const device uint* bank, uint n, uint k) {
    uint y = n/4;
    uint pos = y*(K/4)+k/4;
    return ((const device ushort4*)bank)[pos][n%4];
}
