#include "projection.cuh"
#include "attention.cuh"

namespace packed {
template __global__ void lut<3>(Projection);
template __global__ void lut<4>(Projection);
}
