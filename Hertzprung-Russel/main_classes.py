import numpy
import sklearn
import pandas
import matplotlib
import math
from matplotlib import pyplot as plt
from sklearn import linear_model
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import accuracy_score 
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn import utils
import decimal
import warnings

def gen_conv(pred): 
    if pred == 0: 
        return("Dwarf")
    elif pred == 1: 
        return("Main sequence")
    elif pred == 2: 
        return("Super Giant")
    elif pred == 3: 
        return("Hyper Giant")

def reverse(data):
    rev = []
    for point in data: 
        rev.append(point)
    rev.reverse()
    return rev

def num_neigh(range, step): 
    num_arr = []
    n = step
    while range > n:  
        num_arr.append(n)
        n += step
    return(num_arr)

temp_input = float(input("Input Temperature: ")) # 28000
lum_input = float(input("Input Luminosity: ")) # 60000
mag_input = float(input("Input Magnitude: ")) # -3
gen_point = [(temp_input, mag_input)]
new_point = [(temp_input, lum_input, mag_input)]
print("*" * 80 + "\n")

star_data_fname = "6 class csv.csv.xls"
star_data = pandas.read_csv(star_data_fname, header=0)
temp = star_data["Temperature (K)"]
magnitude = star_data["Absolute magnitude(Mv)"]
lum = star_data["Luminosity(L/Lo)"]
classes = star_data["Star type"].values
temperature = reverse(temp)

star_class = []
counter = 0 
for i in star_data["Star type"]: 
    star_class.append((i, counter))
    counter += 1
dwarf_index = []
main_index = []
super_index = []
hyper_index = []
for pair in star_class: 
    pair_counter = pair[1]
    pair_class = pair[0]
    if pair_class == 0:
        dwarf_index.append(pair_counter)
    elif pair_class == 1:
        dwarf_index.append(pair_counter)
    elif pair_class == 2: 
        dwarf_index.append(pair_counter)
    elif pair_class == 3: 
        main_index.append(pair_counter)
    elif pair_class == 4: 
        super_index.append(pair_counter) 
    elif pair_class == 5: 
        hyper_index.append(pair_counter)

dwarf_data = star_data.iloc[dwarf_index, :]
main_data = star_data.iloc[main_index, :]
super_data = star_data.iloc[super_index, :]
hyper_data = star_data.iloc[hyper_index, :]

main_classes = []
for i in classes: 
    if i <= 2: 
        main_classes.append(0)
    elif i == 3: 
        main_classes.append(1) 
    elif i == 4: 
        main_classes.append(2) 
    elif i == 5: 
        main_classes.append(3)

fig, ax = plt.subplots()
plt.scatter(temp, magnitude, c = main_classes)
ax.set_xlabel(xlabel="Temperature")
ax.set_ylabel(ylabel="Magnitude")
plt.show()

X = star_data[["Temperature (K)", "Absolute magnitude(Mv)"]].values
y = main_classes
shuffled_data = utils.shuffle(X, y, random_state=10)
splt = int(0.8 * len(X))
train_X = shuffled_data[0][:splt]
train_y = shuffled_data[1][:splt]
test_X = shuffled_data[0][splt:]
test_y = shuffled_data[1][splt:]

"""
# KNN Model:

knn = KNeighborsClassifier()
fit_knn = knn.fit(train_X, train_y)

neighbor_arr = num_neigh(50, 1)
acc_scores = []
for choice in neighbor_arr: 
    knn.set_params(n_neighbors=choice)
    knn.fit(train_X, train_y)
    acc_scores.append(knn.score(test_X, test_y))

max_index = acc_scores.index(max(acc_scores))
fit_knn.set_params(n_neighbors=neighbor_arr[max_index])
print(f"accuracy: {accuracy_score(test_y, fit_knn.predict(test_X))}")
"""

"""
# Logistic Regression model:

regression = linear_model.LogisticRegression()
regression.fit(train_X, train_y)
print(f"Star is a {gen_conv(regression.predict(gen_point).reshape(-1, 1))}")
print(f"accuracy: {accuracy_score(test_y, regression.predict(test_X))}")
"""

from sklearn import tree 
from sklearn.tree import DecisionTreeClassifier 
d_tree = DecisionTreeClassifier().fit(train_X, train_y)
print(f"General accuracy: {accuracy_score(test_y, d_tree.predict(test_X))}")

print("*" * 80 + "\n")

if d_tree.predict(gen_point) > 0:
    print("Decision Tree:")
    print(f"Star is a {gen_conv(d_tree.predict(gen_point))}")

elif d_tree.predict(gen_point) == 0: 

    from dwarf_classes import dwarf_sort
    dwarf_sort(temp_input, lum_input, mag_input)