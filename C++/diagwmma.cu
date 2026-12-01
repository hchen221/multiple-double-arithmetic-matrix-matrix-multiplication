// Multiplication of a matrix with ones by a diagonal matrix of twos.

#include <iostream>
#include <vector>
#include <stdio.h>
#include <curand.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <mma.h>

#define Mfrag 8
#define Nfrag 8
#define Kfrag 4
#define dim 64

using namespace std;
using namespace nvcuda;

vector<double> zeros ( int nbr );
// Returns a vector of nbr doubles, all equal to zero.

vector<double> ones ( int nbr );
// Returns a vector of nbr doubles, all equal to one.

vector<double> sequence ( int nbr );
// Returns a vector of nbr doubles, starting at one,
// and incrementing by one.

vector<double> diag ( int n, double nbr );
// Returns a vector of n*n doubles,
// representing a diagonal matrix with nbr on its diagonal.

void write_matrix ( int rows, int cols, vector<double> A );
// Writes the rows-by-cols matrix A.

void cpu_mul
 ( vector<double>& A, vector<double>& B, vector<double>& C );
// Returns in C the product of A and B, computed on the host.
// All matrices have dimension dim.

void gpu_copy ( vector<double>& A, vector<double>& B );
// Uses fragments to copy A into B.

void gpu_mul
 ( vector<double>& A, vector<double>& B, vector<double>& C );
// Returns in C the product of A and B, computed on the device.
// All matrices have dimension dim.

__global__ void matmul ( double* A, double* B, double* C );
// Returns in C the product of A with B.

__global__ void copy1 ( double* from, double* to );
// Copies the dim-by-dim matrix from into the matrix to,
// using one thread.

__global__ void copy2 ( double* from, double* to );
// Copies the dim-by-dim matrix from into the matrix to,
// using dim*dim threads in one block.

int copy_test ( );
// Tests the copying on the GPU of dim-by-dim matrices.

int run_test ( );
/*
 * Generates two dim-by-dim matrices A and B,
 * where A is a diagonal matrix with two on its diagonal,
 * and B is a matrix of ones. */

int main ( int argc, char* argv[] )
{
   cout << "Testing diagonal matrix multiplication ..." << endl;

   // run_test();
   copy_test();

   return 0;
}

int copy_test ( )
{
   vector<double> A = sequence(dim*dim);
   vector<double> B = zeros(dim*dim);

   cout << "-> initializing ..." << endl;

   cout << "A :" << endl;
   write_matrix(dim,dim,A);
   cout << "B :" << endl;
   write_matrix(dim,dim,B);

   gpu_copy(A,B);

   cout << "copied A to B :" << endl;
   write_matrix(dim,dim,B);

   return 0;
}

int run_test ( )
{
   vector<double> A = diag(dim,2.0);
   vector<double> B = ones(dim*dim);
   vector<double> C = zeros(dim*dim);
   vector<double> D = zeros(dim*dim);

   cout << "-> initializing ..." << endl;

   cout << "A :" << endl;
   write_matrix(dim,dim,A);
   cout << "B :" << endl;
   write_matrix(dim,dim,B);
   cout << "C :" << endl;
   write_matrix(dim,dim,C);

   cpu_mul(A, B, C);

   cout << "A*B on CPU :" << endl;
   write_matrix(dim,dim,C);

   gpu_mul(A,B,D);

   cout << "A*B on GPU :" << endl;
   write_matrix(dim,dim,C);

   return 0;
}

vector<double> zeros ( int nbr )
{
   vector<double> result;

   for(int i=0; i<nbr; i++) result.push_back(0.0);

   return result;
}

vector<double> ones ( int nbr )
{
   vector<double> result;

   for(int i=0; i<nbr; i++) result.push_back(1.0);

   return result;
}

vector<double> sequence ( int nbr )
{
   vector<double> result;

   for(int i=0; i<nbr; i++) result.push_back(i+1.0);

   return result;
}

vector<double> diag (int n, double nbr )
{
   vector<double> result = zeros(n*n);

   for(int i=0; i<n; i++) result[i*n+i] = nbr;

   return result;
}

void write_matrix ( int rows, int cols, vector<double> A )
{
   int idx=0;

   for(int i=0; i<rows; i++)
   {
      for(int j=0; j<cols; j++) cout << " " << A[idx++];
      cout << endl;
   }
}

void cpu_mul
 ( vector<double>& A, vector<double>& B, vector<double>& C )
{
   for(int i=0; i<dim; i++)
      for(int j=0; j<dim; j++)
      {
         C[i*dim+j] = 0.0;
         for(int k=0; k<dim; k++)
            C[i*dim+j] += A[i*dim+k]*B[k*dim+j];
      }
}

void gpu_mul
 ( vector<double>& A, vector<double>& B, vector<double>& C )
{

   double* A_d;
   double* B_d;
   double* C_d;
   size_t dsz = dim*dim*sizeof(double);

   cudaMalloc((void**)&A_d,dsz);
   cudaMemcpy(A_d,A.data(),dsz,cudaMemcpyHostToDevice);
   cudaMalloc((void**)&B_d,dsz);
   cudaMemcpy(B_d,B.data(),dsz,cudaMemcpyHostToDevice);
   cudaMalloc((void**)&C_d,dsz);
   cudaMemcpy(C_d,C.data(),dsz,cudaMemcpyHostToDevice);

   matmul<<<1,dim*dim>>>(A_d,B_d,C_d);

   cudaMemcpy(C.data(),C_d,dsz,cudaMemcpyDeviceToHost);
}

void gpu_copy ( vector<double>& A, vector<double>& B )
{

   double* A_d;
   double* B_d;
   size_t dsz = dim*dim*sizeof(double);

   cudaMalloc((void**)&A_d,dsz);
   cudaMemcpy(A_d,A.data(),dsz,cudaMemcpyHostToDevice);
   cudaMalloc((void**)&B_d,dsz);
   cudaMemcpy(B_d,B.data(),dsz,cudaMemcpyHostToDevice);

   //copy1<<<1,1>>>(A_d,B_d);
   copy2<<<1,dim*dim>>>(A_d,B_d);

   cudaMemcpy(B.data(),B_d,dsz,cudaMemcpyDeviceToHost);
}

__global__ void copy1 ( double* from, double* to )
{
   wmma::fragment<wmma::accumulator, Mfrag, Nfrag, Kfrag, double> c_frag;

   for(int k=0; k<dim*dim; k+=Kfrag/2)
   {
      wmma::load_matrix_sync(c_frag,from+k,1,wmma::mem_row_major);
      wmma::store_matrix_sync(to+k,c_frag,1,wmma::mem_row_major);
   }
}

__global__ void copy2 ( double* from, double* to )
{
   int idx = 2*threadIdx.x;

   wmma::fragment<wmma::accumulator, Mfrag, Nfrag, Kfrag, double> c_frag;

   wmma::load_matrix_sync(c_frag,from+idx,1,wmma::mem_row_major);
   wmma::store_matrix_sync(to+idx,c_frag,1,wmma::mem_row_major);
}

__global__ void matmul ( double* A, double* B, double* C )
{
   int idx = threadIdx.x;

   // wmma::fragment<wmma::matrix_a, Mfrag, Nfrag, Kfrag, double, wmma::row_major> a_frag;
   // wmma::fragment<wmma::matrix_b, Mfrag, Nfrag, Kfrag, double, wmma::row_major> b_frag;
   wmma::fragment<wmma::accumulator, Mfrag, Nfrag, Kfrag, double> c_frag;

   wmma::load_matrix_sync(c_frag,C+idx,1,wmma::mem_row_major);
   /*
   for(int k=0; k<dim; k+=Kfrag)
   {    
      wmma::load_matrix_sync(a_frag,A+k,1);
      wmma::load_matrix_sync(b_frag,B+k,1);
      wmma::mma_sync(c_frag,a_frag,b_frag,c_frag);
   }
   */
   wmma::store_matrix_sync(C+idx,c_frag,1,wmma::mem_row_major);
}

