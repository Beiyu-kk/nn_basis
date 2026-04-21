class matrix_multiply():
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def m_times(self):
        row_a = len(self.a)
        col_a = len(self.a[0])
        col_b = len(self.b[0])
        c = [[0 for _ in range(col_b)] for _ in range(row_a) ]
        for i in range(row_a):
            for j in range(col_b):
                for k in range(col_a):
                    c[i][j] += a[i][k] * b[k][j]
        return c

if __name__ == "__main__":
    a = [[1,0],[0,1]]
    b = [[1,2],[3,4]]
    t = matrix_multiply(a, b)
    output = t.m_times()
    print(output)