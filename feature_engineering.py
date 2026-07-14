from sklearn.datasets import load_iris
import pandas as pd 

iris = load_iris(as_frame=True)

df = iris.frame

df.rename(columns={"target": "species"}, inplace=True)

df["petal_area"] = df["petal length (cm)"] * df["petal width (cm)"]

df["sepal_area"] = df["sepal length (cm)"] * df["sepal width (cm)"]

df["petal_ratio"] = df["petal length (cm)"] / df["petal width (cm)"]

df.to_csv("data/iris.csv", index=False)

print(df.head())
 