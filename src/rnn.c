/* Copyright (c) 2008-2011 Octasic Inc.
                 2012-2017 Jean-Marc Valin */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <math.h>
#include "opus_types.h"
#include "common.h"
#include "arch.h"
#include "tansig_table.h"
#include "rnn.h"
#include "rnn_data.h"
#include <stdio.h>
#if defined(__XCC__)
#include <xtensa/config/core-isa.h>
#if XCHAL_HAVE_HIFI4 && XCHAL_HAVE_HIFI4_VFPU
#include <xtensa/tie/xt_hifi4.h>
#include <xtensa/tie/xt_FP.h>
#define RNN_HIFI4
#endif
#endif

static OPUS_INLINE float tansig_approx(float x)
{
    int i;
    float y, dy;
    float sign=1;
    /* Tests are reversed to catch NaNs */
    if (!(x<8))
        return 1;
    if (!(x>-8))
        return -1;
#ifndef FIXED_POINT
    /* Another check in case of -ffast-math */
    if (celt_isnan(x))
       return 0;
#endif
    if (x<0)
    {
       x=-x;
       sign=-1;
    }
    i = (int)(.5f+25*x); /* x >= 0 here, so truncation is floor */
    x -= .04f*i;
    y = tansig_table[i];
    dy = 1-y*y;
    y = y + x*dy*(1 - y*x);
    return sign*y;
}

static OPUS_INLINE float sigmoid_approx(float x)
{
   return .5f + .5f*tansig_approx(.5f*x);
}

static OPUS_INLINE float relu(float x)
{
   return x < 0 ? 0 : x;
}

#ifdef RNN_HIFI4
/* The weights are 8 bit already. With the input scaled to 16 bit the sums are done with integers,
 * 8 products at a time, and only the results are converted back to float. This is the usual
 * scheme for recurrent networks on small cores, see M. Rusci et al., "Accelerating RNN-based
 * Speech Enhancement on a Multi-Core MCU with Mixed FP16-INT8 Post-Training Quantization", 2022.
 * A sum of up to MAX_INPUTS products of 8 x 16 bit fits in 32 bit. */
#define MAX_INPUTS 512

/* Scale x to 16 bit and return the value of one LSB, or 0 if x is all zeros. */
static float quantize_input(ae_int16 *q, const float *x, int M)
{
   int j;
   float peak = 0;
   float scale;
   for (j=0;j<M;j++) {
      float a = x[j] < 0 ? -x[j] : x[j];
      peak = a > peak ? a : peak;
   }
   if (!(peak > 0))
      return 0;
   scale = 32767.f/peak;
   for (j=0;j<M;j++) {
      float v = x[j]*scale;
      ((short *)q)[j] = (short)(v < 0 ? v - .5f : v + .5f);
   }
   return peak*(1.f/32767.f);
}

/* Rows of weights handled together, few enough for them to stay in the data cache. */
#define ROW_BLOCK 16

static void matvec_acc(float *sum, const rnn_weight *w, int stride, const float *x, int M, int N)
{
   ae_int16 q[MAX_INPUTS] __attribute__((aligned(8)));
   ae_int32x2 acc[3*MAX_NEURONS/2];
   float lsb = quantize_input(q, x, M);
   int first, rows, i, j;
   int vec = 0;
   if (lsb == 0)
      return;
   /* the vector loads need the weights of a row to start at a multiple of 4 */
   if ((((size_t)w | stride) & 3) == 0)
      vec = N & ~7;
   for (i=0;i<vec/2;i++)
      acc[i] = AE_ZERO32();
   for (first=0;first<M && vec;first+=rows) {
      const signed char *row = (const signed char *)w + first*stride;
      rows = IMIN(M - first, ROW_BLOCK);
#if XCHAL_HAVE_CACHE_BLOCKOPS
      /* have the next rows on their way from memory while these are used */
      if (first + rows < M)
         XT_DPFR_B((const int *)(row + rows*stride), IMIN(M - first - rows, ROW_BLOCK)*stride);
#endif
      for (i=0;i<vec;i+=8) {
         const signed char *p = row + i;
         const ae_int16 *pq = q + first;
         ae_int32x2 *a = acc + i/2;
         ae_int32x2 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
         for (j=0;j<rows;j++) {
            ae_int16x4 v, w0, w1;
            AE_L16_IP(v, pq, sizeof(ae_int16));
            w0 = AE_L8X4F_I(p, 0);
            w1 = AE_L8X4F_I(p, 4);
            p += stride;
            AE_MULA16X4(a0, a1, AE_SRAI16(w0, 8), v);
            AE_MULA16X4(a2, a3, AE_SRAI16(w1, 8), v);
         }
         a[0] = a0;
         a[1] = a1;
         a[2] = a2;
         a[3] = a3;
      }
   }
   for (i=0;i<vec;i++)
      sum[i] += ((const int *)acc)[i]*lsb;
   for (;i<N;i++) {
      const signed char *p = (const signed char *)w + i;
      int s = 0;
      for (j=0;j<M;j++)
         s += p[j*stride]*((const short *)q)[j];
      sum[i] += s*lsb;
   }
}

/* tanh(x) for two values, with the rational approximation of the vector code in Opus: no branches
 * and no table, at most 6e-5 off. */
static OPUS_INLINE xtfloatx2 tanh_x2(xtfloatx2 x)
{
   xtfloatx2 x2 = x*x;
   xtfloatx2 num = 96.39235687f, den = 413.36801147f;
   xtfloatx2 n0 = 952.52801514f, d0 = 952.72399902f;
   XT_MADD_SX2(num, x2, (xtfloatx2)0.60863042f);
   XT_MADD_SX2(den, x2, (xtfloatx2)11.88600922f);
   XT_MADD_SX2(n0, x2, num);
   XT_MADD_SX2(d0, x2, den);
   x = XT_DIV_SX2(x*n0, d0);
   return XT_MAX_SX2(XT_MIN_SX2(x, (xtfloatx2)1.f), (xtfloatx2)-1.f);
}

/* y = gain*tanh(scale*x) + offset */
static void vec_tanh(float *y, const float *x, float scale, float gain, float offset, int N)
{
   const xtfloatx2 *px = (const xtfloatx2 *)x;
   xtfloatx2 *py = (xtfloatx2 *)y;
   ae_valign ax = XT_LASX2PP(px), ay = AE_ZALIGN64();
   xtfloatx2 v;
   int i;
   for (i=0;i<N-1;i+=2) {
      xtfloatx2 o = offset;
      XT_LASX2IP(v, ax, px);
      XT_MADD_SX2(o, tanh_x2(v*(xtfloatx2)scale), (xtfloatx2)gain);
      XT_SASX2IP(o, ay, py);
   }
   XT_SASX2POSFP(ay, py);
   if (i<N)
      y[i] = gain*tansig_approx(scale*x[i]) + offset;
}
#else
static void vec_tanh(float *y, const float *x, float scale, float gain, float offset, int N)
{
   int i;
   for (i=0;i<N;i++)
      y[i] = gain*tansig_approx(scale*x[i]) + offset;
}

/* sum[0..N) += x * w[0..N): the weights are stored one input per row, so walk them row by row
 * (sequential reads) instead of column by column (a cache line per weight). */
static OPUS_INLINE void axpy_w(float *sum, const rnn_weight *w, float x, int N)
{
   int i;
   for (i=0;i<N;i++)
      sum[i] += w[i]*x;
}

static void matvec_acc(float *sum, const rnn_weight *w, int stride, const float *x, int M, int N)
{
   int j;
   for (j=0;j<M;j++)
      axpy_w(sum, w + j*stride, x[j], N);
}
#endif

static void compute_dense(const DenseLayer *layer, float *output, const float *input)
{
   int i;
   int N, M;
   int stride;
   float sum[MAX_NEURONS];
   M = layer->nb_inputs;
   N = layer->nb_neurons;
   stride = N;
   for (i=0;i<N;i++)
      sum[i] = layer->bias[i];
   matvec_acc(sum, layer->input_weights, stride, input, M, N);
   if (layer->activation == ACTIVATION_SIGMOID) {
      vec_tanh(output, sum, .5f*WEIGHTS_SCALE, .5f, .5f, N);
   } else if (layer->activation == ACTIVATION_TANH) {
      vec_tanh(output, sum, WEIGHTS_SCALE, 1.f, 0.f, N);
   } else if (layer->activation == ACTIVATION_RELU) {
      for (i=0;i<N;i++)
         output[i] = relu(WEIGHTS_SCALE*sum[i]);
   } else {
     *(int*)0=0;
   }
}

static void compute_gru(const GRULayer *gru, float *state, const float *input)
{
   int i;
   int N, M;
   int stride;
   /* the sums of the update gate, the reset gate and the output, in the order of the weights */
   float zrh[3*MAX_NEURONS];
   float *z = zrh, *r, *h;
   float sr[MAX_NEURONS];
   M = gru->nb_inputs;
   N = gru->nb_neurons;
   stride = 3*N;
   r = zrh + N;
   h = zrh + 2*N;
   for (i=0;i<3*N;i++)
      zrh[i] = gru->bias[i];
   /* All three use the same input and both gates the same state, so read each row of weights once. */
   matvec_acc(zrh, gru->input_weights, stride, input, M, 3*N);
   matvec_acc(zrh, gru->recurrent_weights, stride, state, N, 2*N);
   vec_tanh(zrh, zrh, .5f*WEIGHTS_SCALE, .5f, .5f, 2*N);
   for (i=0;i<N;i++)
      sr[i] = state[i]*r[i];
   /* Output. */
   matvec_acc(h, gru->recurrent_weights + 2*N, stride, sr, N, N);
   for (i=0;i<N;i++) {
      float sum = h[i];
      if (gru->activation == ACTIVATION_SIGMOID) sum = sigmoid_approx(WEIGHTS_SCALE*sum);
      else if (gru->activation == ACTIVATION_TANH) sum = tansig_approx(WEIGHTS_SCALE*sum);
      else if (gru->activation == ACTIVATION_RELU) sum = relu(WEIGHTS_SCALE*sum);
      else *(int*)0=0;
      h[i] = z[i]*state[i] + (1-z[i])*sum;
   }
   for (i=0;i<N;i++)
      state[i] = h[i];
}

#define INPUT_SIZE 42

void compute_rnn(RNNState *rnn, float *gains, float *vad, const float *input) {
  int i;
  float dense_out[MAX_NEURONS];
  float gru_input[MAX_NEURONS*3];
  compute_dense(rnn->model->input_dense, dense_out, input);
  compute_gru(rnn->model->vad_gru, rnn->vad_gru_state, dense_out);
  compute_dense(rnn->model->vad_output, vad, rnn->vad_gru_state);
  for (i=0;i<rnn->model->input_dense_size;i++) gru_input[i] = dense_out[i];
  for (i=0;i<rnn->model->vad_gru_size;i++) gru_input[i+rnn->model->input_dense_size] = rnn->vad_gru_state[i];
  for (i=0;i<INPUT_SIZE;i++) gru_input[i+rnn->model->input_dense_size+rnn->model->vad_gru_size] = input[i];
  compute_gru(rnn->model->noise_gru, rnn->noise_gru_state, gru_input);

  for (i=0;i<rnn->model->vad_gru_size;i++) gru_input[i] = rnn->vad_gru_state[i];
  for (i=0;i<rnn->model->noise_gru_size;i++) gru_input[i+rnn->model->vad_gru_size] = rnn->noise_gru_state[i];
  for (i=0;i<INPUT_SIZE;i++) gru_input[i+rnn->model->vad_gru_size+rnn->model->noise_gru_size] = input[i];
  compute_gru(rnn->model->denoise_gru, rnn->denoise_gru_state, gru_input);
  compute_dense(rnn->model->denoise_output, gains, rnn->denoise_gru_state);
}
