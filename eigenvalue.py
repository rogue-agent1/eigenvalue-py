#!/usr/bin/env python3
"""Eigenvalue computation — power iteration and QR algorithm."""
import math

def power_iteration(A, num_iter=100):
    n = len(A); b = [1]*n
    for _ in range(num_iter):
        Ab = [sum(A[i][j]*b[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(x*x for x in Ab))
        b = [x/norm for x in Ab]
    eigenvalue = sum(sum(A[i][j]*b[j] for j in range(n))*b[i] for i in range(n))
    return eigenvalue, b

def qr_eigenvalues(A, num_iter=100):
    n = len(A); M = [row[:] for row in A]
    for _ in range(num_iter):
        # Simple QR via Gram-Schmidt
        Q = [[0]*n for _ in range(n)]; R = [[0]*n for _ in range(n)]
        cols = [[M[i][j] for i in range(n)] for j in range(n)]; ortho = []
        for j in range(n):
            v = list(cols[j])
            for k in range(j):
                R[k][j] = sum(ortho[k][i]*cols[j][i] for i in range(n))
                v = [v[i]-R[k][j]*ortho[k][i] for i in range(n)]
            R[j][j] = math.sqrt(sum(x*x for x in v))
            if R[j][j] < 1e-15: ortho.append(v); continue
            ortho.append([x/R[j][j] for x in v])
        for i in range(n):
            for j in range(n): Q[i][j] = ortho[j][i]
        # M = R * Q
        M = [[sum(R[i][k]*Q[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return [M[i][i] for i in range(n)]

def main():
    A = [[2,1],[1,3]]
    ev, vec = power_iteration(A)
    print(f"Dominant eigenvalue: {ev:.4f}")
    evs = qr_eigenvalues(A)
    print(f"All eigenvalues: {[f'{e:.4f}' for e in evs]}")

if __name__ == "__main__": main()
