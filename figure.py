from pickle import load
import matplotlib.pyplot as plt

with open("data.pk",'rb') as file:
    data=load(file)

X=data["x"]
Y=data["y"]
l=data['erreur']
w=data["w"]
b=data['b']
plt.figure(figsize=(8,5))
plt.scatter(X, Y, color='blue', label='Données réelles')
plt.plot(X, w*X+b, color='red', label='Droite de régression')
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Nuage de points et droite de régression")
plt.legend()
plt.grid(True)
plt.savefig("regression.png", dpi=300)   
plt.close()

plt.figure(figsize=(8,5))
plt.plot(range(10000000), l, color='purple')
plt.xlabel("Itérations")
plt.ylabel("Coût L(w,b)")
plt.title("Évolution de la fonction de coût pendant l'entraînement")
plt.grid(True)
plt.savefig("fonctionCout.png", dpi=300) 
plt.close()
