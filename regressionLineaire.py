import numpy as np
np.random.seed(123)
from pickle import dump
# Données
X = np.random.rand(100,1)
Y = 10 + 20*X + np.random.rand(100,1)
m = len(X)

# Fonction de cout
def l(yPredit):
    return (1/(2*m)) * np.sum((yPredit - Y)**2)

# La valeur de Y predite par la fonctio f
def f(w, b):
    return w*X + b

#Actualiser la variable w
def W(w, pas, b):
    return w - pas*(1/m)*np.sum(X*(f(w,b) - Y))

#Actualiser la variable b
def B(b, pas, w):
    return b - pas*(1/m)*np.sum(f(w,b) - Y)

liste = []
w, b = 0.0, 0.0
pas = 0.000015 # taux d’apprentissage

#Boucle d'apprentissage
for i in range(10000000):
    wTemp, bTemp = w, b
    w = W(wTemp, pas, bTemp)
    b = B(bTemp, pas, wTemp)
    liste.append(float(l(f(w,b))))
print(liste[-1],liste[0])
data={"w":w,"b":b,"erreur":liste,"x":X,"y":Y}
with open("data.pk","wb") as file:
    dump(data,file)