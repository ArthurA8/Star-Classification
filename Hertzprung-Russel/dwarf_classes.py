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
from sklearn import utils
import decimal
import warnings


# Exported Dwarf Function:

def dwarf_sort(temp, lum, mag): 

    temp_input = float(temp) # 28000
    lum_input = float(lum) # 60000
    mag_input = float(mag) # -3
    gen_point = [(temp_input, mag_input)]
    new_point = [(temp_input, lum_input, mag_input)]

    star_data_fname = "6 class csv.csv.xls"
    star_data = pandas.read_csv(star_data_fname, header=0)
    temp = star_data["Temperature (K)"]
    magnitude = star_data["Absolute magnitude(Mv)"]
    lum = star_data["Luminosity(L/Lo)"]
    classes = star_data["Star type"]

    def reverse(data):
        rev = []
        for point in data: 
            rev.append(point)
        rev.reverse()
        return rev

    temperature = reverse(temp)

    star_class = []
    counter = 0 
    for i in star_data["Star type"]: 
        star_class.append((i, counter))
        counter += 1
    dwarf_index = []
    for pair in star_class: 
        pair_counter = pair[1]
        pair_class = pair[0]
        if pair_class == 0:
            dwarf_index.append(pair_counter)
        elif pair_class == 1:
            dwarf_index.append(pair_counter)
        elif pair_class == 2: 
            dwarf_index.append(pair_counter)

    dwarf_data = star_data.iloc[dwarf_index, :]

    
    def print_vec_stats(vec, name: str):
        print(f"{name}:-\n")
        print(f"{numpy.mean(vec)=}")
        print(f"{numpy.median(vec)=}")
        print(f"{numpy.std(vec)=}")
        print(f"{numpy.min(vec)=}")
        print(f"{numpy.max(vec)=}")
        data_range = numpy.max(vec) - numpy.min(vec)
        print(f"{data_range=}")
        print("*" * 80 + "\n")
        

    show_twod = False
    #print(f"{show_twod=}")
    if show_twod:
        fig, ax = plt.subplots()
        plt.scatter(temperature, magnitude, c=classes)
        ax.set_xlabel(xlabel="Temperature")
        ax.set_ylabel(ylabel="Magnitude")
        plt.legend()
        plt.show()

    # by inspection: dwarf_index is four groups: [0-29, 60-89, 120-149, 180-209]
    # of each group the first 10 are Star_type 0
    # of each group the next 10 are Star_type 1
    # of each group the last 10 are Star_type 2
    #print(f"{dwarf_data.head()=}")

    dwarf_classes = dwarf_data["Star type"].values
    unique_dwarf_classes = numpy.unique(dwarf_classes)
    #print(f"{unique_dwarf_classes=}")
    five_indices = numpy.where(dwarf_classes == 5)[0]
    #print(f"{five_indices=}")

    # creates interactive prompt, can print variables, then ctrl-z to continue on windows
    #import code; code.interact(local=dict(globals(), **locals()))

    dwarf_temp = dwarf_data["Temperature (K)"]
    dwarf_lum = dwarf_data["Luminosity(L/Lo)"]
    dwarf_mag = dwarf_data["Absolute magnitude(Mv)"]

    # HACK for graph: multiply to increase visual range
    # Reasonable for graphing, but not for analysis, machine learning, etc
    mag_scale_factor = 1000.0
    print(f"{mag_scale_factor=}")
    dwarf_mag *= mag_scale_factor
    unique_colours = ["red", "green", "blue"]
    color_map = {0: unique_colours[0], 1: unique_colours[1], 2: unique_colours[2]}
    #unique_colours = ["red", "green", "blue", "purple"]
    #color_map = {0: unique_colours[0], 1: unique_colours[1], 2: unique_colours[2], 5: unique_colours[3]}
    colors = [color_map[item] for item in dwarf_classes]

    """
    print_vec_stats(dwarf_temp, "dwarf_temp")
    print_vec_stats(dwarf_lum, "dwarf_lum")
    print_vec_stats(dwarf_mag, "dwarf_mag")
    """

    # stackoverflow 76047803, 37711538, 8891994
    show_first_threed = True
    print(f"{show_first_threed=}")
    if show_first_threed:
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        #ax = fig.gca(projection='3d')
        ax.scatter(dwarf_temp, dwarf_lum, dwarf_mag, c=colors)
        ax.set_xlabel('temp-X') # , fontsize=20, rotation=150)
        ax.set_ylabel('lum-Y')
        ax.set_zlabel('mag-Z') #, fontsize=30, rotation=60)
        plt.title("3dplot: temp-X, lum-Y, mag-Z")
        plt.show()


    show_second_threed = False 
    #print(f"{show_second_threed=}")
    if show_second_threed:
        plt.axes(projection="3d")
        plt.scatter(dwarf_temp, dwarf_lum, dwarf_mag)
        plt.show()

    print("*" * 80 + "\n")
    # KNN 

    from sklearn.neighbors import KNeighborsClassifier

    print("KNN:")
    knn = KNeighborsClassifier(n_neighbors=3)
    data_points = list(zip(dwarf_temp, dwarf_lum, dwarf_mag))

    # Proportional representation:
    
    index_0 = []
    index_1 = []
    index_2 = []
    dwarf_class_list = []
    for i in dwarf_classes: 
        dwarf_class_list.append(i)
    n = 0
    for i in dwarf_class_list: 
        if i == 0: 
            index_0.append(n)
        elif i == 1: 
            index_1.append(n) 
        elif i == 2: 
            index_2.append(n)
        n += 1

    class_0 = []
    class_1 = []
    class_2 = []
    for i in index_0: 
        class_0.append(data_points[i])
    for i in index_1: 
        class_1.append(data_points[i])
    for i in index_2: 
        class_2.append(data_points[i])

    train_points = class_0[:int(len(class_0) * 0.8)] + class_1[:int(len(class_1) * 0.8)] + class_2[:int(len(class_2) * 0.8)]
    test_points = class_0[int(len(class_0) * 0.8):] + class_1[int(len(class_1) * 0.8):] + class_2[int(len(class_2) * 0.8):]
    train_class = dwarf_classes[index_0[:int(len(index_0) * 0.8)] + index_1[:int(len(index_1) * 0.8)] + index_2[:int(len(index_2) * 0.8)]]
    test_class = dwarf_classes[index_0[int(len(index_0) * 0.8):] + index_1[int(len(index_1) * 0.8):] + index_2[int(len(index_2) * 0.8):]]

    def conv(predict): 
        if predict == 0: 
            return "Brown Dwarf"
        elif predict == 1: 
            return "Red Dwarf"
        elif predict == 2: 
            return "White Dwarf"

    knn.fit(train_points, train_class)
    prediction = knn.predict(new_point)
    print(f"Star is a {conv(prediction)}")

    # Accuracy testing 

    from sklearn import metrics 

    def overlap(train, test): 
        train_index = []
        overlap_index = []
        for term in train: 
            train_index.append(data_points.index(term))
        for term in test: 
            if data_points.index(term) in train_index: 
                overlap_index.append(data_points.index(term))
        if overlap_index: 
            print(f'Points of overlap {overlap_index}')
        else: 
            print('No overlapping points')

    overlap(train_points, test_points)

    actual = test_class 
    predicted = knn.predict(test_points)

    confusion_matrix = metrics.confusion_matrix(actual, predicted)
    matrix_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = [0,1,2])
    matrix_display.plot()
    plt.show()

    accuracy = metrics.accuracy_score(actual, predicted)
    print(f"model accuracy = {accuracy}") 
  