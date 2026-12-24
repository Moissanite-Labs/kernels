extern "C" float bench_vector_ms(const uint8_t* img, uint32_t* swar, const int* map,
                                 uint8_t* pred, int n, int dim, int mode, int iters) {
    struct Ctx {
        const uint8_t* img;
        uint32_t* swar;
        const int* map;
        uint8_t* pred;
        int n, dim, mode;
    } ctx{img, swar, map, pred, n, dim, mode};
    return time_cuda_loop(5, iters, [](void* ptr) {
        Ctx* c = static_cast<Ctx*>(ptr);
        int nw = (c->n + 31) / 32;
        PACKER<<<dim3((c->n + 255) / 256, TILES), dim3(32, 8)>>>(
            reinterpret_cast<const PIXELS*>(c->img), c->swar, c->map, c->n, c->dim);
        if (c->mode == 1)
            lop3_infer_compact_u8<<<(nw + 127) / 128, 128>>>(c->swar, c->pred, nw, c->n);
        if (c->mode == 2)
            lop3_infer_cached_u8<<<(nw + 127) / 128, 128>>>(c->swar, c->pred, nw, c->n);
    }, &ctx);
}
