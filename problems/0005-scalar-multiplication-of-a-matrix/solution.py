def scalar_multiply(matrix: list[list[int|float]], scalar: int|float) -> list[list[int|float]]:
    # Your code here

    if not matrix:
        return []
    
    #for i in range(len(matrix)):
    #    for j in range(len(matrix[0])):
    #        matrix[i][j] *= scalar

    #return matrix

    #non mutating version
    return [[entry * scalar for entry in row] for row in matrix]