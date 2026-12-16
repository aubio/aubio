#define AUBIO_UNSTABLE 1

// this file uses the unstable aubio api, please use aubio_pitch instead
// see src/pitch/pitch.h and tests/src/pitch/test-pitch.c

#include <aubio.h>
#include "utils_tests.h"

int main (void)
{
  uint_t n = 10; // compute n times
  uint_t win_s = 1024; // window size
  // create some vectors
  fvec_t * in = new_fvec (win_s); // input buffer
  fvec_t * out = new_fvec (1); // input buffer
  // create pitch object
  aubio_pitchschmitt_t * o = new_aubio_pitchschmitt(win_s);
  uint_t i;

  while ( n-- ) {
    aubio_pitchschmitt_do (o,in, out);
  };

  // a triangle wave with a period of 100 samples, ending near a peak: the
  // last sample of the block is above the trigger level, so the trigger
  // loop used to read one sample past the end of its buffer
  for (i = 0; i < win_s; i++) {
    smpl_t p = (i % 100) / 100.;
    in->data[i] = .5 * (p < .25 ? 4. * p : p < .75 ? 2. - 4. * p : 4. * p - 4.);
  }
  aubio_pitchschmitt_do (o, in, out);
  if (out->data[0] < 99. || out->data[0] > 101.) {
    PRINT_ERR("schmitt found a period of %f, expected 100\n", out->data[0]);
    return 1;
  }

  del_aubio_pitchschmitt(o);
  del_fvec(in);
  del_fvec(out);
  aubio_cleanup();

  return 0;
}

