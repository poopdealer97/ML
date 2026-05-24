#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <assert.h>

#ifndef NN_H
#define NN_H

typedef struct {
  size_t rows;
  size_t cols;
  size_t stride;
  float *es;
} Mat;

Mat mat_alloc(size_t rows, size_t cols);
void mat_dot(Mat dst, Mat a, Mat b);
void mat_add(Mat dst, Mat a);
Mat mat_row(Mat m, size_t row);
void mat_copy(Mat dst, Mat src);
void mat_print(Mat m, const char *name);
void mat_rand(Mat m, float min, float max);
void mat_fill(Mat m, size_t value);
#define MAT_PRINT(m) mat_print(m, #m)
void mat_activate(Mat m);

typedef struct {
  size_t count;
  Mat *ws;
  Mat *bs;
  Mat *as;
} NN;

#define NN_INPUT(nn) (nn).as[0]
#define NN_OUTPUT(nn) (nn).as[(nn).count]

NN nn_alloc(size_t *arch, size_t arch_count);
void nn_print(NN nn, const char *name);
#define NN_PRINT(m) nn_print(m, #m)
void nn_rand(NN nn, float min, float max);
void nn_forward(NN nn);
float nn_cost(NN nn, Mat ti, Mat to);
void nn_finite_diff(NN nn, NN g, float eps, Mat ti, Mat to);
void nn_learn(NN nn, NN g, float rate);

#endif // NN_H

#ifdef NN_IMPLEMENTATION

#define MAT_AT(m, i, j) (m).es[(i)*(m).stride + (j)]

Mat mat_alloc (size_t rows, size_t cols)
{
  Mat m;
  m.rows = rows;
  m.cols = cols;
  m.stride = cols;
  m.es = malloc(sizeof(*m.es) * rows * cols);
  assert (m.es != NULL);
  return m;
}

void mat_dot(Mat dst, Mat a, Mat b)
{
  assert(a.cols == b.rows);
  assert(dst.rows == a.rows);
  assert(dst.cols == b.cols);
  for (size_t i = 0; i < a.cols; ++i) {
    for (size_t j = 0; j < b.rows; ++j) {
      MAT_AT(dst, i, j) = 0;
      for (size_t k = 0; k < a.cols; ++k) {
	MAT_AT(dst, i, j) += MAT_AT(a, i, k) * MAT_AT(b, k, j);
      }
    }
  }
}

void mat_add(Mat dst, Mat a)
{
  assert(dst.cols == a.cols);
  assert(dst.rows == a.rows);

  for (size_t i = 0; i < dst.rows; ++i) {
    for (size_t j = 0; j < dst.cols; ++j) {
      MAT_AT(dst, i, j) += MAT_AT(a, i, j);
    }
  }
}

void mat_print(Mat m, const char *name)
{
  printf("%s = [\n", name);
  for (size_t i = 0; i < m.rows; ++i) {
    printf("\t");
    for (size_t j = 0; j < m.cols; ++j) {
      printf("%f ", MAT_AT(m, i, j));
    }
    printf("\n");
  }
  printf("]\n");
}

void mat_rand(Mat m, float min, float max)
{
  for (size_t i = 0; i < m.rows; ++i) {
    for (size_t j = 0; j < m.cols; ++j) {
      MAT_AT(m, i, j) = ((float)rand() / (float)RAND_MAX) * (max - min) + min;
    }
  }
}

void mat_fill(Mat m, size_t value)
{
  for (size_t i = 0; i < m.rows; ++i) {
    for (size_t j = 0; j < m.cols; ++j) {
      MAT_AT(m, i, j) = value;
    }
  }
}

float reLuFunction(float value)
{
  if (value < 0.0f) {
    value = 0;
  }

  return value;
}

void mat_activate(Mat m)
{
  for (size_t i = 0; i < m.rows; ++i) {
    for (size_t j = 0; j < m.cols; ++j) {
      MAT_AT(m, i, j) = reLuFunction(MAT_AT(m, i, j));
    }
  }
}

Mat mat_row(Mat m, size_t row)
{
  return (Mat) {
    .rows = 1,
    .cols = m.cols,
    .stride = m.stride,
    .es = &MAT_AT(m, row, 0),  
  };
}

void mat_copy(Mat dst, Mat src)
{
  assert(dst.rows == src.rows);
  assert(dst.cols == src.cols);

  for (size_t i = 0; i < dst.rows; ++i) {
    for (size_t j = 0; j < dst.cols; ++j) {
      MAT_AT(dst, i, j) = MAT_AT(src, i ,j);
    }
  }
}

NN nn_alloc(size_t *arch, size_t arch_count)
{
  NN nn;
  nn.count = arch_count - 1;

  nn.ws = malloc(sizeof(*nn.ws) * nn.count);
  assert(nn.ws != NULL);
  nn.bs = malloc(sizeof(*nn.bs) * nn.count);
  assert(nn.bs != NULL);
  nn.as = malloc(sizeof(*nn.as) * arch_count);
  assert(nn.as != NULL);

  nn.as[0] = mat_alloc(1, arch[0]);
  for (size_t i = 1; i < arch_count; ++i) {
    nn.ws[i - 1] = mat_alloc(nn.as[i - 1].cols, arch[i]);
    nn.bs[i - 1] = mat_alloc(1, arch[i]);
    nn.as[i] = mat_alloc(1, arch[i]);
  }
  
  return nn;
}

void nn_print(NN nn, const char *name)
{
  printf("%s = [\n", name);
  char wsName[10];
  char bsName[10];
  
  for (size_t i = 0; i < nn.count; ++i) {
    sprintf(wsName, "ws%zu", i);
    sprintf(bsName, "bs%zu", i);
    mat_print(nn.ws[i], wsName);
    mat_print(nn.bs[i], bsName);
  }
  printf("]\n");
}

void nn_rand(NN nn, float min, float max)
{
  for (size_t i = 0; i < nn.count; ++i) {
    mat_rand(nn.ws[i], min, max);
    mat_rand(nn.bs[i], min, max);
  }
}

void nn_forward(NN nn)
{
  for (size_t i = 0; i < nn.count; ++i) {
    mat_dot(nn.as[i + 1], nn.as[i], nn.ws[i]);
    mat_add(nn.as[i + 1], nn.bs[i]);
    mat_activate(nn.as[i + 1]);
  }
}

float nn_cost(NN nn, Mat ti, Mat to)
{
  assert(ti.rows == to.rows);
  assert(to.cols == NN_OUTPUT(nn).cols);
  float cost = 0;

  size_t rows = ti.rows;
  size_t cols = to.cols;

  for (size_t i = 0; i < rows; ++i) {
    Mat x = mat_row(ti, i);
    Mat y = mat_row(to, i);

    mat_copy(NN_INPUT(nn), x);
    nn_forward(nn);

    for (size_t j = 0; j < cols; ++j) {
      float d = MAT_AT(NN_OUTPUT(nn), 0, j) - MAT_AT(y, 0, j);
      cost += d*d;
    }
  }

  return cost/rows;
}

void nn_finite_diff(NN nn, NN g, float eps, Mat ti, Mat to)
{
  float saved;
  float cost = nn_cost(nn, ti, to);
  
  for (size_t i = 0; i < nn.count; ++i) {
    for (size_t j = 0; j < nn.ws[i].rows; ++j) {
      for (size_t k = 0; k < nn.ws[i].cols; ++k) {
	saved = MAT_AT(nn.ws[i], j, k);
	MAT_AT(nn.ws[i], j, k) += eps;
	MAT_AT(g.ws[i], j, k) = (nn_cost(nn, ti, to) - cost)/eps;
	MAT_AT(nn.ws[i], j, k) = saved;
      }
    }

    for (size_t j = 0; j < nn.bs[i].rows; ++j) {
      for (size_t k = 0; k < nn.bs[i].cols; ++k) {
	saved = MAT_AT(nn.bs[i], j, k);
	MAT_AT(nn.bs[i], j, k) += eps;
	MAT_AT(g.bs[i], j, k) = (nn_cost(nn, ti, to) - cost)/eps;
	MAT_AT(nn.bs[i], j, k) = saved;
      }
    }
  }
}

void nn_learn(NN nn, NN g, float rate)
{
  for (size_t i = 0; i < nn.count; ++i) {
    for (size_t j = 0; j < nn.ws[i].rows; ++j) {
      for (size_t k = 0; k < nn.ws[i].cols; ++k) {
	MAT_AT(nn.ws[i], j, k) -= rate*MAT_AT(g.ws[i], j, k);
      }
    }

    for (size_t j = 0; j < nn.bs[i].rows; ++j) {
      for (size_t k = 0; k < nn.bs[i].cols; ++k) {
        MAT_AT(nn.bs[i], j, k) -= rate*MAT_AT(g.bs[i], j, k);
      }
    }
  }
}

#endif // NN_IMPLEMENTATION
