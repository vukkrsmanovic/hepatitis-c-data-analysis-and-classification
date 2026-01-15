import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = pd.read_csv('/Users/vuk/Desktop/Desktop - Vuk’s MacBook Air/SOM/11_hepatitis_c_dataset.csv', delimiter=',',
                   header=0)

##

data['Sex'] = data['Sex'].replace({'f': 0})
data['Sex'] = data['Sex'].replace({'m': 1})

for kolona in data.columns:
    if kolona != 'Category' and kolona != 'Sex':
        data[kolona] = data[kolona].replace({'?': 0})

for kolona in data.columns:
    if kolona != 'Category' and kolona != 'Sex':
        data[kolona] = data[kolona].astype(float)

for kolona in data.columns:
    if kolona != 'Category' and kolona != 'Sex':
        data[kolona] = data[kolona].replace({0: data[kolona].mean()})

data['Category'] = data['Category'].replace({'0=Blood Donor': '0'})
data['Category'] = data['Category'].replace({'1=Other': '1'})

data['Category'] = data['Category'].replace({'0s=suspect Blood Donor': '1'})
data['Category'] = data['Category'].replace({'1=Hepatitis': '1'})
data['Category'] = data['Category'].replace({'2=Fibrosis': '1'})
data['Category'] = data['Category'].replace({'3=Cirrhosis': '1'})

print(data['Category'].value_counts())

data.to_csv('11_hepatitis_c_dataset.csv', index=False)


##

# 2. racunanje IG

##


def infoD(kol):
    un = np.unique(kol)
    ind = 0
    for u in un:
        pi = np.sum(kol == u) / len(kol)
        ind -= pi * np.log2(pi)

    return ind


klasa = data.iloc[:, 0]
ind = infoD(klasa)

print(ind)

broj_koraka = 10
IG = []
for ob in range(1, data.shape[-1]):
    kol = data.iloc[:, ob]

    un = np.unique(kol)
    if len(un) > broj_koraka:
        korak = (np.max(kol) - np.min(kol)) / broj_koraka
        kol = np.floor(kol / korak) * korak
        un = np.unique(kol)

    infoDA = 0
    for u in un:
        pom = klasa[kol == u]
        indj = infoD(pom)
        dj = np.sum(kol == u)
        d = len(kol)

        infoDA += dj * indj / d

    IG.append([data.columns[ob], ind - infoDA])

IGdf = pd.DataFrame(IG, columns=['obelezje', 'IG'])

IGdf.sort_values(by='IG', inplace=True, ascending=False)
print(IGdf)

top_10_features = IGdf.head(10)['obelezje'].tolist()

data.to_csv('11_hepatitis_c_dataset.csv', index=False)


def get_correlation(data, string):
    correlation = data.corr(method=string)
    plt.figure()
    sns.heatmap(correlation, annot=True)
    plt.title(string)
    # plt.show()


# spirmanov i pirsonov koeficijent korelacije
get_correlation(data[top_10_features], 'pearson')
get_correlation(data[top_10_features], 'spearman')
# plt.show()

correlations = data.corr()['Category'].abs().sort_values(ascending=False)
top_2_features = correlations.index[1:3]
feature_1 = top_2_features[0]
feature_2 = top_2_features[1]
plt.figure(figsize=(10, 6))
sns.scatterplot(data=data, x=feature_1, y=feature_2, hue='Category', palette='Set1')
plt.title(f'Raspodela odbiraka po klasama za obelezja {feature_1} i {feature_2}')
plt.xlabel(feature_1)
plt.ylabel(feature_2)
plt.legend(title='Klasa')
# plt.show()


##


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

X = data[top_10_features]
y = data['Category']

lda = LDA(n_components=1)
X_lda = lda.fit_transform(X, y)

explained_variance_ratio = lda.explained_variance_ratio_
print("Procenat obuhvacene varijanse:", explained_variance_ratio[0])

if explained_variance_ratio >= 0.8:
    print('Minimalan broj dimenzija na koji mozemo redukovati skup je 1')
else:
    print('Jedna dimanzija nema zadovoljavajuci procenat varijanse')

plt.figure()
plt.scatter(X_lda[y == 0], np.zeros((1, np.sum(y == 0))), marker='*')
plt.scatter(X_lda[y == 1], np.zeros((1, np.sum(y == 1))), marker='.')
plt.title('LDA')
plt.legend(['Negativni', 'Pozitivni'])
# plt.show()

cov_matrix = data[top_10_features].cov()
print(cov_matrix)

##

Z1 = np.concatenate((-X_lda[y == 0], -np.ones((np.sum(y == 0), 1))), axis=1).T
Z2 = np.concatenate((X_lda[y == 1], np.ones((np.sum(y == 1), 1))), axis=1).T

U = np.append(Z1, Z2, axis=1)

G = np.append(0.5 * np.ones((np.sum(y == 0), 1)), np.ones((np.sum(y == 1), 1)), axis=0)

W = np.linalg.inv(U @ U.T) @ U @ G

v1 = W[0]
v0 = W[1]

plt.figure()
plt.scatter(X_lda[y == 0], np.zeros((1, np.sum(y == 0))), marker='*')
plt.scatter(X_lda[y == 1], np.zeros((1, np.sum(y == 1))), marker='.')

x1t = np.array([min(X_lda), max(X_lda)])
x2t = -v1 * x1t - v0

plt.plot(x1t, x2t, label='Klasifikaciona prava')
plt.title('Linearni klasifikator na bazi zeljenog izlaza')
plt.xlabel('LDA')
plt.legend(['Negativni', 'Pozitivni', 'Klasifikaciona prava'])
# plt.show()


from sklearn.metrics import confusion_matrix

predicted_classes = lda.predict(X)
conf_mat = confusion_matrix(y, predicted_classes)

plt.figure()
sns.heatmap(conf_mat, annot=True, fmt='g', cbar=False)
plt.title('Konfuziona matrica')
plt.xlabel('Predicted')
plt.ylabel('True')


def mere_u_evaluaciji(conf_mat):
    TP = conf_mat[1, 1]
    TN = conf_mat[0, 0]
    FP = conf_mat[0, 1]
    FN = conf_mat[1, 0]

    senzitivnost = TP / (TP + FN)
    specificnost = TN / (TN + FP)
    ppv = TP / (TP + FP)
    npv = TN / (TN + FN)
    tacnost = (TP + TN) / (TP + TN + FP + FN)
    lazni_alarm = 1 - specificnost
    f_score = 2 * (senzitivnost * ppv) / (senzitivnost + ppv)
    propustena_detekcija = 1 - senzitivnost
    balansirana_tacnost = 0.5 * (senzitivnost + specificnost)

    print(f"Senzitivnost: {senzitivnost:.5f}")
    print(f"Specifičnost: {specificnost:.5f}")
    print(f"Pozitivna prediktivna vrednost (PPV): {ppv:.5f}")
    print(f"Negativna prediktivna vrednost (NPV): {npv:.5f}")
    print(f"Tacnost: {tacnost:.5f}")
    print(f"Balansirana tačnost: {balansirana_tacnost:.5f}")
    print(f"Lazni alarm (False Alarm): {lazni_alarm:.5f}")
    print(f"Propustena detekcija (Missed detection): {propustena_detekcija:.5f}")
    print(f"F-score: {f_score:.5f}")


mere_u_evaluaciji(conf_mat)

## KNN klasifikator

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier as KNN

X = data.drop('Category', axis=1).values
Y = data['Category'].values

Xtrening, Xtest, Ytrening, Ytest = train_test_split(X, Y, train_size=0.7, random_state=42, stratify=Y)
# Xtrening = X; Xtest = X; Ytrening = Y; Ytest = Y

k = 10
pred = np.zeros((Xtest.shape[0],))
for i in range(Xtest.shape[0]):
    tren_test = Xtest[i, :]
    dist = np.linalg.norm(Xtrening - tren_test, axis=1)
    idx = np.argsort(dist)[:k]
    najblizi_klase = Ytrening[idx]
    val, cnt = np.unique(najblizi_klase, return_counts=True)
    pred[i] = val[np.argmax(cnt)]

acc = accuracy_score(Ytest, pred)
print(f'Tacnost klasifikacije za K = {k} je : ' + str(acc * 100) + '%.')

conf_mat = confusion_matrix(Ytest, pred)
plt.figure()
sns.heatmap(conf_mat, annot=True, fmt='g', cbar=False)
plt.title('Konfuziona matrica za KNN klasifikator // k = 10')

# plt.show()
print()
mere_u_evaluaciji(conf_mat)
print()

neighbours = np.arange(1, 100, 2)
acc = np.zeros(neighbours.size)
for i, k in enumerate(neighbours):
    knn_model = KNN(n_neighbors=k)
    knn_model.fit(Xtrening, Ytrening)
    y_pred_knn = knn_model.predict(Xtest)
    acc[i] = accuracy_score(Ytest, y_pred_knn)

bestAcc = np.max(acc)
bestK = neighbours[np.argmax(acc)]

plt.figure()
plt.plot(neighbours, acc)
plt.axvline(x=bestK, color='k', linestyle='--')
plt.xlabel('Broj suseda (k)')
plt.ylabel('Tacnost')
plt.title('Optimacija broja suseda (k) za KNN')
plt.grid()
# plt.show()

print('Najbolja tacnost se dobija za K = ' + str(bestK) + ' i iznosi ' + str(bestAcc * 100) + '%.')

optimal_knn = KNN(n_neighbors=bestK)
optimal_knn.fit(Xtrening, Ytrening)
y_pred_optimal = optimal_knn.predict(Xtest)

conf_mat_optimal = confusion_matrix(Ytest, y_pred_optimal)
plt.figure()
sns.heatmap(conf_mat_optimal, annot=True, fmt='g', cbar=False)
plt.title('Konfuziona matrica za optimalni KNN model')

print()
mere_u_evaluaciji(conf_mat_optimal)
print()
# plt.show()


###


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from keras.src import Sequential
from keras.src.layers import Dense
# from keras.src.layers import Input
import tensorflow
from keras.src.callbacks import EarlyStopping
from keras.src.regularizers import L2


Xtrening, Xtest, Dtrening, Dtest = train_test_split(X, Y, test_size=0.2, shuffle=True, random_state=20)

model = Sequential()
# model.add(Input(shape=(np.shape(X)[1],)))
model.add(Dense(5, activation='relu', input_dim=X.shape[1]))
model.add(Dense(1, activation='sigmoid'))

model.compile('adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# es = EarlyStopping(monitor='val_loss', mode='min', patience=20, verbose=1)
max_epoha = 500
history = model.fit(x=Xtrening, y=Dtrening, epochs=max_epoha, batch_size=32, shuffle=True, verbose=0,
                    validation_data=(Xtest, Dtest))

Ypred = model.predict(Xtest)
Ypred = np.round(Ypred)
conf_mat = confusion_matrix(Dtest, Ypred)

plt.figure()
sns.heatmap(conf_mat, annot=True, fmt='g', cbar=False)
plt.title('Konfuziona matrica neuralna')

plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['loss', 'val_loss'])

YpredTrening = model.predict(Xtrening, verbose=0)
YpredTrening = np.round(YpredTrening)
YpredTest = model.predict(Xtest, verbose=0)
YpredTest = np.round(YpredTest)

Atrening = accuracy_score(Dtrening, YpredTrening)
print('Tačnost na trening skupu iznosi: ' + str(Atrening * 100) + '%.')
Atest = accuracy_score(Dtest, YpredTest)
print('Tačnost na test skupu iznosi: ' + str(Atest * 100) + '%.')

print()
mere_u_evaluaciji(conf_mat)

plt.show()
