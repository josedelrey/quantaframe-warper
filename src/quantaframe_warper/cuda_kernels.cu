// CUDA implementation of the existing pull-map and material rendering contracts.

__device__ float2 sample2(const float2* image, int w, int h, float x, float y) {
    x = nearbyintf(x * 32.0f) / 32.0f;
    y = nearbyintf(y * 32.0f) / 32.0f;
    int ix = (int)floorf(x), iy = (int)floorf(y);
    float fx = x - ix, fy = y - iy;
    float2 result = make_float2(0, 0);
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
        float weight = (i ? fx : 1-fx) * (j ? fy : 1-fy);
        float2 value = image[min(max(iy+j, 0), h-1)*w + min(max(ix+i, 0), w-1)];
        result.x += weight * value.x;
        result.y += weight * value.y;
    }
    return result;
}

extern "C" __global__ void warp_rgba(const float* source, const float2* field,
                                     float* output, int w, int h, float strength) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w*h) return;
    float x = nearbyintf(((p % w) + field[p].x * strength) * 32.0f) / 32.0f;
    float y = nearbyintf(((p / w) + field[p].y * strength) * 32.0f) / 32.0f;
    int ix = (int)floorf(x), iy = (int)floorf(y);
    float fx = x-ix, fy = y-iy;
    for (int c = 0; c < 4; c++) {
        float value = 0;
        for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
            int sx = ix+i, sy = iy+j;
            if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
                value += source[(sy*w+sx)*4+c] * (i ? fx : 1-fx) * (j ? fy : 1-fy);
            }
        }
        output[p*4+c] = value;
    }
}

extern "C" __global__ void composite_layer(const float* layer, float* result, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    for (int c = 0; c < 3; c++) {
        result[p*3+c] = layer[p*4+c] + result[p*3+c] * (1-layer[p*4+3]);
    }
}

extern "C" __global__ void warp_nearest_rgba(const float4* source, const float2* field,
    float4* output, int w, int h, float strength) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w*h) return;
    int x = __float2int_rn((p % w) + field[p].x * strength);
    int y = __float2int_rn((p / w) + field[p].y * strength);
    output[p] = (x >= 0 && x < w && y >= 0 && y < h)
        ? source[y*w+x] : make_float4(0, 0, 0, 0);
}

extern "C" __global__ void codec_owners(const int* boxes, int* owner, int w, int h) {
    int i = blockIdx.x;
    int l = boxes[i*4], r = boxes[i*4+1], t = boxes[i*4+2], b = boxes[i*4+3];
    int width = r-l;
    if (width <= 0 || b <= t) return;
    for (int k = threadIdx.x; k < width*(b-t); k += blockDim.x) {
        atomicMax(owner + (t+k/width)*w + l+k%width, i+1);
    }
}

extern "C" __global__ void hybrid_field(const int* owner, const float2* vectors,
    const float2* flow, const unsigned char* valid, float2* output,
    int w, int h, int fw, int fh, int has_flow, float blend) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w*h) return;
    int block = owner[p];
    float2 codec = vectors[block];
    if (!has_flow) { output[p] = codec; return; }
    float x = ((p%w)+0.5f)*fw/w-0.5f, y = ((p/w)+0.5f)*fh/h-0.5f;
    int ix = (int)floorf(x), iy = (int)floorf(y);
    float fx = x-ix, fy = y-iy, accepted = 0;
    float2 fallback = make_float2(0, 0);
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
        int q = min(max(iy+j, 0), fh-1)*fw + min(max(ix+i, 0), fw-1);
        float weight = (i ? fx : 1-fx) * (j ? fy : 1-fy);
        fallback.x += weight*flow[q].x;
        fallback.y += weight*flow[q].y;
        accepted += weight*valid[q];
    }
    fallback.x *= (float)w/fw;
    fallback.y *= (float)h/fh;
    if (accepted >= 1.0f-1e-6f) {
        if (!block) codec = fallback;
        else if (blend) {
            codec.x = (1-blend)*codec.x + blend*fallback.x;
            codec.y = (1-blend)*codec.y + blend*fallback.y;
        }
    }
    output[p] = codec;
}

extern "C" __global__ void advance_vertices(const float2* previous, const float2* field,
                                            float2* output, int n, int w, int h, float strength) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 p = previous[i], q = p;
    if (p.x < 0 || p.x >= w || p.y < 0 || p.y >= h) { output[i] = p; return; }
    float2 original = sample2(field, w, h, p.x, p.y);
    for (int k = 0; k < 5; k++) {
        float2 value = sample2(field, w, h, q.x, q.y);
        float ex = q.x+value.x*strength-p.x, ey = q.y+value.y*strength-p.y;
        if (ex == 0 && ey == 0) break;
        float2 right = sample2(field, w, h, q.x+1, q.y);
        float2 left = sample2(field, w, h, q.x-1, q.y);
        float2 bottom = sample2(field, w, h, q.x, q.y+1);
        float2 top = sample2(field, w, h, q.x, q.y-1);
        float a = 1+(right.x-left.x)*strength/2, b = (bottom.x-top.x)*strength/2;
        float c = (right.y-left.y)*strength/2, d = 1+(bottom.y-top.y)*strength/2;
        float det = a*d-b*c;
        float sx = ex, sy = ey;
        if (fabsf(det) > 0.01f) { sx = (d*ex-b*ey)/det; sy = (a*ey-c*ex)/det; }
        q.x -= fminf(fmaxf(sx, -128), 128);
        q.y -= fminf(fmaxf(sy, -128), 128);
    }
    float2 value = sample2(field, w, h, q.x, q.y);
    float ex = q.x+value.x*strength-p.x, ey = q.y+value.y*strength-p.y;
    output[i] = ex*ex+ey*ey < 1 ? q : make_float2(p.x-original.x*strength, p.y-original.y*strength);
}

__device__ bool barycentric(const float* tri, int x, int y, double* s, double* t) {
    float ax = tri[4]-tri[0], ay = tri[5]-tri[1];
    float bx = tri[8]-tri[0], by = tri[9]-tri[1];
    float det = ax*by-ay*bx;
    if (fabsf(det) < 1e-8f) return false;
    double dx = (double)x-tri[0], dy = (double)y-tri[1];
    *s = (dx*by-dy*bx)/det;
    *t = (ax*dy-ay*dx)/det;
    return *s >= -1e-5 && *t >= -1e-5 && *s+*t <= 1+1e-5;
}

extern "C" __global__ void triangle_owners(const float* triangles, int* owner, int w, int h) {
    int id = blockIdx.x;
    const float* tri = triangles + id*12;
    int l = max(0, (int)ceilf(fminf(tri[0], fminf(tri[4], tri[8]))));
    int r = min(w-1, (int)floorf(fmaxf(tri[0], fmaxf(tri[4], tri[8]))));
    int t = max(0, (int)ceilf(fminf(tri[1], fminf(tri[5], tri[9]))));
    int b = min(h-1, (int)floorf(fmaxf(tri[1], fmaxf(tri[5], tri[9]))));
    if (r < l || b < t) return;
    int width = r-l+1;
    for (int p = threadIdx.x; p < width*(b-t+1); p += blockDim.x) {
        int x = l+p%width, y = t+p/width;
        double s, v;
        if (barycentric(tri, x, y, &s, &v)) atomicMax(owner+y*w+x, id);
    }
}

extern "C" __global__ void texture_rgba(const float* triangles, const int* owner,
    const float* texture, float* output, int w, int h, int tw, int th) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w*h) return;
    int id = owner[p];
    if (id < 0) { for (int c = 0; c < 4; c++) output[p*4+c] = 0; return; }
    const float* tri = triangles+id*12;
    double s, t;
    barycentric(tri, p%w, p/w, &s, &t);
    double u = tri[2]+s*(tri[6]-tri[2])+t*(tri[10]-tri[2]);
    double v = tri[3]+s*(tri[7]-tri[3])+t*(tri[11]-tri[3]);
    int x = min(max(__double2int_rn(u), 0), tw-1), y = min(max(__double2int_rn(v), 0), th-1);
    for (int c = 0; c < 4; c++) output[p*4+c] = texture[(y*tw+x)*4+c];
}

extern "C" __global__ void pixel_owners(const float2* points, const float2* start,
    unsigned long long* owner, int n, int w, int h, float dx, float dy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = (int)floorf(points[i].x+0.5f), y = (int)floorf(points[i].y+0.5f);
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    float priority = start[i].x*dx+start[i].y*dy;
    if (priority == 0) priority = 0.0f;
    // Ordered float bits preserve negative priorities too. Pixel ID breaks ties
    // in the same source scan order as the CPU collision buffer.
    unsigned int bits = __float_as_uint(priority);
    unsigned int key = bits & 0x80000000U ? ~bits : bits ^ 0x80000000U;
    unsigned long long ranked = ((unsigned long long)key << 32) | (unsigned int)(i+1);
    atomicMax(owner+y*w+x, ranked);
}

extern "C" __global__ void pixel_rgba(const unsigned long long* owner, const float4* colors,
    const float4* coverage, float4* output, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    unsigned int id = (unsigned int)owner[p];
    output[p] = id ? colors[id-1] : coverage[p];
}
