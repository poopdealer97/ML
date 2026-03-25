#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <assert.h>

#ifndef NN_H
#define NN_H

typedef struct {
  size_t rows;
  size_t cols;
  float *es;
} Mat;

Mat mat_alloc(size_t rows, size_t cols);
void mat_dot(Mat dst, Mat a, Mat b);
void mat_add(Mat dst, Mat a);
void mat_print(Mat a);

#endif // NN_H

#ifdef NN_IMPLEMENTATION

#define MAT_AT(m, i, j) (m).es[(i)*(m).cols + (j)]

Mat mat_alloc (size_t rows, size_t cols)
{
  Mat m;
  m.rows = rows;
  m.cols = cols;
  m.es = malloc(sizeof(*m.es) * rows * cols);
  assert (m.es != NULL);
  return m;
}

void mat_dot(Mat dst, Mat a, Mat b)
{
  (void) dst;
  (void) a;
  (void) b;
}

void mat_add(Mat dst, Mat a)
{
  assert(dst.cols == a.cols);
  assert(dst.rows == a.rows);

  for (size_t i = 0; i < dst.rows; ++i) {
    for (size_t j = 0; j < a.rows; ++j) {
      MAT_AT(dst, i, j) += MAT_AT(a, i, j);
    }
  }
}

void mat_print(Mat m)
{
  for (size_t i = 0; i < m.rows; ++i) {
    for (size_t j = 0; j < m.cols; ++j) {
      printf("%f\t", MAT_AT(m, i, j));
    }
    printf("\n");
  }
}

#endif // NN_IMPLEMENTATION
