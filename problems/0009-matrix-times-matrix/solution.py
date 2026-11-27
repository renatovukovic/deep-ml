def matrixmul(a:list[list[int|float]],
              b:list[list[int|float]])-> list[list[int|float]]:
    
    # Handle empty matrix edge cases
    if not a or not a[0] or not b or not b[0]:
        return -1

    #columns of first matrix and rows of second have to be the same
    if len(a[0]) != len(b):
        return -1


    c = []

    for i in range(len(a)):
        c.append([])
        row = a[i]
        for j in range(len(b[0])):
            current = 0
            for k in range(len(a[0])):
                current += a[i][k] * b[k][j]
            c[i].append(current)

    
    return c