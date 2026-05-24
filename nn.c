#define NN_IMPLEMENTATION
#include "nn.h"
#include <time.h>

float td[] = {
  0, 0, 0, 0,
  0, 0, 1, 0,
  0, 1, 0, 0,
  0, 1, 1, 1,
  1, 0, 0, 0,
  1, 0, 1, 1,
  1, 1, 0, 1,
  1, 1, 1, 1,
};

int main(void)
{  
  srand(time(0));

  size_t stride = 4;
  size_t n = sizeof(td)/sizeof(td[0])/4;
  Mat ti = {
    .rows = n,
    .cols = 3,
    .stride = stride,
    .es = td
  };

  Mat to = {
    .rows = n,
    .cols = 1,
    .stride = stride,
    .es = td + 3,
  };

  printf("-----------------------------------------\n");
  
  MAT_PRINT(ti);
  MAT_PRINT(to);

  printf("-----------------------------------------\n");
  
  size_t arch[] = {3, 3, 1};
  NN nn = nn_alloc(arch, sizeof(arch)/sizeof(arch[0]));
  NN g = nn_alloc(arch, sizeof(arch)/sizeof(arch[0]));
  nn_rand(nn, 0, 1);

  float eps = 0.01f;
  float rate = 0.01f;

  printf("cost = %f\n", nn_cost(nn, ti, to));

  printf("-----------------------------------------\n");
  
  for (size_t i = 0; i < 1000 * 100; ++i) {
    nn_finite_diff(nn, g, eps, ti, to);
    nn_learn(nn, g, rate);
  }

  for (size_t i = 0; i < 2; ++i) {
    for (size_t j = 0; j < 2; ++j) {
      for (size_t k = 0; k < 2; ++k) {
	MAT_AT(NN_INPUT(nn), 0, 0) = i;
	MAT_AT(NN_INPUT(nn), 0, 1) = j;
	MAT_AT(NN_INPUT(nn), 0, 2) = k;
	nn_forward(nn);
	printf("%zu + %zu + %zu = %f\n", i, j, k, MAT_AT(NN_OUTPUT(nn), 0, 0));
      }
      /*
	MAT_AT(NN_INPUT(nn), 0, 0) = i;
	MAT_AT(NN_INPUT(nn), 0, 1) = j;
	nn_forward(nn);
	printf("%zu ^ %zu = %f\n", i, j, MAT_AT(NN_OUTPUT(nn), 0, 0));
      */
    }
  }
  printf("-----------------------------------------\n");
  printf("cost = %f\n", nn_cost(nn, ti, to));
  printf("-----------------------------------------\n");
  
  return 0;
}
