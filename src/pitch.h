/* Copyright (c) 2007-2008 CSIRO
   Copyright (c) 2007-2009 Xiph.Org Foundation
   Written by Jean-Marc Valin */
/**
   @file pitch.h
   @brief Pitch analysis
 */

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
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifndef PITCH_H
#define PITCH_H

//#include "modes.h"
//#include "cpu_support.h"
#include "arch.h"
#if defined(__XCC__) && !defined(FIXED_POINT)
#include <xtensa/config/core-isa.h>
#if XCHAL_HAVE_HIFI4 && XCHAL_HAVE_HIFI4_VFPU
#include <xtensa/tie/xt_hifi4.h>
#include <xtensa/tie/xt_FP.h>
#define PITCH_HIFI4
#endif
#endif

void rnn_pitch_downsample(celt_sig *x[], opus_val16 *x_lp,
      int len, int C);

void rnn_pitch_search(const opus_val16 *x_lp, opus_val16 *y,
                  int len, int max_pitch, int *pitch);

opus_val16 rnn_remove_doubling(opus_val16 *x, int maxperiod, int minperiod,
      int N, int *T0, int prev_period, opus_val16 prev_gain);


#ifdef PITCH_HIFI4
/* Two pairs of x per loop against four lags. The pairs of y for lag i + 2 are those of lag i, one
 * pair later, and the ones for the odd lags are made from the even ones, so y is read once. */
static OPUS_INLINE void xcorr_kernel(const float *x, const float *y, float sum[4], int len)
{
   const xtfloatx2 *px = (const xtfloatx2 *)x;
   const xtfloatx2 *py = (const xtfloatx2 *)y;
   ae_valign ax = XT_LASX2PP(px);
   ae_valign ay = XT_LASX2PP(py);
   xtfloatx2 s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
   xtfloatx2 x0, x1, y0, y1, y2, y3;
   int j;
   XT_LASX2IP(y0, ay, py);
   XT_LASX2IP(y1, ay, py);
   for (j=0;j<len-3;j+=4) {
      XT_LASX2IP(x0, ax, px);
      XT_LASX2IP(x1, ax, px);
      XT_LASX2IP(y2, ay, py);
      XT_LASX2IP(y3, ay, py);
      XT_MADD_SX2(s0, x0, y0);
      XT_MADD_SX2(s1, x0, XT_SEL32_LH_SX2(y0, y1));
      XT_MADD_SX2(s2, x0, y1);
      XT_MADD_SX2(s3, x0, XT_SEL32_LH_SX2(y1, y2));
      XT_MADD_SX2(t0, x1, y1);
      XT_MADD_SX2(t1, x1, XT_SEL32_LH_SX2(y1, y2));
      XT_MADD_SX2(t2, x1, y2);
      XT_MADD_SX2(t3, x1, XT_SEL32_LH_SX2(y2, y3));
      y0 = y2;
      y1 = y3;
   }
   sum[0] += XT_RADD_SX2(s0 + t0);
   sum[1] += XT_RADD_SX2(s1 + t1);
   sum[2] += XT_RADD_SX2(s2 + t2);
   sum[3] += XT_RADD_SX2(s3 + t3);
   for (;j<len;j++) {
      sum[0] += x[j]*y[j];
      sum[1] += x[j]*y[j + 1];
      sum[2] += x[j]*y[j + 2];
      sum[3] += x[j]*y[j + 3];
   }
}

static OPUS_INLINE float celt_inner_prod(const float *x, const float *y, int N)
{
   const xtfloatx2 *px = (const xtfloatx2 *)x;
   const xtfloatx2 *py = (const xtfloatx2 *)y;
   ae_valign ax = XT_LASX2PP(px), ay = XT_LASX2PP(py);
   xtfloatx2 s0 = 0.f, s1 = 0.f, x0, x1, y0, y1;
   float xy;
   int i;
   for (i=0;i<N-3;i+=4) {
      XT_LASX2IP(x0, ax, px);
      XT_LASX2IP(x1, ax, px);
      XT_LASX2IP(y0, ay, py);
      XT_LASX2IP(y1, ay, py);
      XT_MADD_SX2(s0, x0, y0);
      XT_MADD_SX2(s1, x1, y1);
   }
   xy = XT_RADD_SX2(s0 + s1);
   for (;i<N;i++)
      xy += x[i]*y[i];
   return xy;
}
#else
/* OPT: This is the kernel you really want to optimize. It gets used a lot
   by the prefilter and by the PLC. */
static OPUS_INLINE void xcorr_kernel(const opus_val16 * x, const opus_val16 * y, opus_val32 sum[4], int len)
{
   int j;
   opus_val16 y_0, y_1, y_2, y_3;
   celt_assert(len>=3);
   y_3=0; /* gcc doesn't realize that y_3 can't be used uninitialized */
   y_0=*y++;
   y_1=*y++;
   y_2=*y++;
   for (j=0;j<len-3;j+=4)
   {
      opus_val16 tmp;
      tmp = *x++;
      y_3=*y++;
      sum[0] = MAC16_16(sum[0],tmp,y_0);
      sum[1] = MAC16_16(sum[1],tmp,y_1);
      sum[2] = MAC16_16(sum[2],tmp,y_2);
      sum[3] = MAC16_16(sum[3],tmp,y_3);
      tmp=*x++;
      y_0=*y++;
      sum[0] = MAC16_16(sum[0],tmp,y_1);
      sum[1] = MAC16_16(sum[1],tmp,y_2);
      sum[2] = MAC16_16(sum[2],tmp,y_3);
      sum[3] = MAC16_16(sum[3],tmp,y_0);
      tmp=*x++;
      y_1=*y++;
      sum[0] = MAC16_16(sum[0],tmp,y_2);
      sum[1] = MAC16_16(sum[1],tmp,y_3);
      sum[2] = MAC16_16(sum[2],tmp,y_0);
      sum[3] = MAC16_16(sum[3],tmp,y_1);
      tmp=*x++;
      y_2=*y++;
      sum[0] = MAC16_16(sum[0],tmp,y_3);
      sum[1] = MAC16_16(sum[1],tmp,y_0);
      sum[2] = MAC16_16(sum[2],tmp,y_1);
      sum[3] = MAC16_16(sum[3],tmp,y_2);
   }
   if (j++<len)
   {
      opus_val16 tmp = *x++;
      y_3=*y++;
      sum[0] = MAC16_16(sum[0],tmp,y_0);
      sum[1] = MAC16_16(sum[1],tmp,y_1);
      sum[2] = MAC16_16(sum[2],tmp,y_2);
      sum[3] = MAC16_16(sum[3],tmp,y_3);
   }
   if (j++<len)
   {
      opus_val16 tmp=*x++;
      y_0=*y++;
      sum[0] = MAC16_16(sum[0],tmp,y_1);
      sum[1] = MAC16_16(sum[1],tmp,y_2);
      sum[2] = MAC16_16(sum[2],tmp,y_3);
      sum[3] = MAC16_16(sum[3],tmp,y_0);
   }
   if (j<len)
   {
      opus_val16 tmp=*x++;
      y_1=*y++;
      sum[0] = MAC16_16(sum[0],tmp,y_2);
      sum[1] = MAC16_16(sum[1],tmp,y_3);
      sum[2] = MAC16_16(sum[2],tmp,y_0);
      sum[3] = MAC16_16(sum[3],tmp,y_1);
   }
}

/*We make sure a C version is always available for cases where the overhead of
  vectorization and passing around an arch flag aren't worth it.*/
static OPUS_INLINE opus_val32 celt_inner_prod(const opus_val16 *x,
      const opus_val16 *y, int N)
{
   int i;
   opus_val32 xy=0;
   for (i=0;i<N;i++)
      xy = MAC16_16(xy, x[i], y[i]);
   return xy;
}
#endif

static OPUS_INLINE void dual_inner_prod(const opus_val16 *x, const opus_val16 *y01, const opus_val16 *y02,
      int N, opus_val32 *xy1, opus_val32 *xy2)
{
   int i;
   opus_val32 xy01=0;
   opus_val32 xy02=0;
   for (i=0;i<N;i++)
   {
      xy01 = MAC16_16(xy01, x[i], y01[i]);
      xy02 = MAC16_16(xy02, x[i], y02[i]);
   }
   *xy1 = xy01;
   *xy2 = xy02;
}

void rnn_pitch_xcorr(const opus_val16 *_x, const opus_val16 *_y,
      opus_val32 *xcorr, int len, int max_pitch);

#endif
