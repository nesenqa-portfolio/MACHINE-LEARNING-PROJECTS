def interpofindX (x1,y1,x2,y2,y):
    x = x1 + (y-y1)*(x2-x1)/(y2-y1)
    return round(x,4)
def interpofindY (x1,y1,x2,y2,x):
    y = (x-x1)*(y2-y1)/(x2-x1) + y1
    return round(y,4)
print(interpofindY(3,568,10,789,5))
print(interpofindX(3,568,10,789,631.14))
    