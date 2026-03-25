#define NN_IMPLEMENTATION
#include "nn.h"

int main(void)
{
  Mat m = mat_alloc(2, 2);
  Mat dst = mat_alloc(2, 2);
  mat_add(dst, m);
  mat_print(dst);
  return 0;
}
