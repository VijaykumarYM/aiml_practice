import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_diabetes
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay,auc,roc_curve,classification_report

class LogisticRegressionScratch:
    def __init__(self,learning_rate=0.01,iterations= 1000):
        self.lr = learning_rate
        self.iterations = iterations
        self.weights =None
        self.bias = 0
        self.cost_history =[]

    def sigmoid(self,z):
        return 1/(1+np.exp(-z))

    def cost(self,h,y):
        m = len(y)
        return -(1/m) * np.sum(y*np.log(h) + (1-y)*np.log(1-h))
    
    def fit(self,x,y):
        m,n = x.shape
        self.weights = np.zeros(n)

        for _ in range(self.iterations):
            z=np.dot(x,self.weights)  + self.bias
            h = self.sigmoid(z)

            dw = (1/m) * np.dot(x.T,(h-y))
            db = (1/m) * np.sum(h -y)

            self.weights-=self.lr * dw
            self.bias -= self.lr * db

            self.cost_history.append(self.cost(h,y))
    
    def predict(self,x):
        return (self.sigmoid(np.dot(x,self.weights) + self.bias) >= 0.5).astype(int)
    

diabetis = load_diabetes()
x,y =diabetis.data , diabetis.target

y_binary = (y <np.median(y)).astype(int)
x_train, x_test, y_train, y_test = train_test_split(
    x, y_binary, test_size=0.2,random_state=42
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = LogisticRegressionScratch(learning_rate=0.1,iterations=1000)
model.fit(x_train,y_train)

predictions = model.predict(x_test)
accuracy = np.mean(predictions == y_test)
print(f"Model Accuracy: {accuracy:.2f}")

plt.plot(model.cost_history)
plt.title("Cost Function Convergence")
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.grid(True)
plt.show()

cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])

disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix for Logistic Regression")
plt.show()
y_pred = model.predict(x_test)

