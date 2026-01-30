## chess-games analysis
## gerekli kütüphanelerin içe aktarımı
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt       # Grafik çizimi
import seaborn as sbn 
df = pd.read_csv("games.csv")
print(df.head())
print(df.columns)

numeric_df = df.select_dtypes(include=np.number)
print(numeric_df.corr()["turns"].sort_values())
plt.figure(figsize=(10,5))
sbn.histplot(df["turns"], bins=30)
plt.title("Satranç Oyunlarının Hamle Sayısı Dağılımı")
plt.xlabel("Hamle Sayısı")
plt.ylabel("Oyun Sayısı")
plt.show()

upper_limit = df["turns"].quantile(0.99) # Aşırı uzun oyunları (outlier) elemek için
print(upper_limit)
df_filtered = df[df["turns"] <= upper_limit]

## “ Hamle sayısı dağılımında grafiği bozan aşırı uzun oyunlar bulunduğu için,
## üst %1’lik dilim çıkarılarak daha temsil edici bir dağılım elde edilmiştir. ”
plt.figure(figsize=(10,5))
sbn.histplot(df_filtered["turns"], bins=30)
plt.title("Satranç Oyunlarının Hamle Sayısı Dağılımı (Outlier Temizlenmiş)")
plt.xlabel("Hamle Sayısı")
plt.ylabel("Oyun Sayısı")
plt.show()

## şimdi en çok hangi açılışların oynandığına bakacağız.
top_openings = df["opening_name"].value_counts().head(10)

plt.figure(figsize=(12,6))
sbn.barplot(
    x=top_openings.values,
    y=top_openings.index
)
plt.title("En Çok Oynanan 10 Satranç Açılışı")
plt.xlabel("Oyun Sayısı")
plt.ylabel("Açılış")
plt.show()

## Bu grafik, oyunların hangi taraf tarafından kazanıldığını göstermektedir.
sbn.countplot(x="winner", data=df)
plt.title("Kazanan Dağılımı")
plt.show()

## Bu grafik, hamle sayısı (turns) ile diğer sayısal değişkenler arasındaki
## lineer ilişkiyi göstermektedir.
numeric_df.corr()["turns"].sort_values().plot(kind="bar", figsize=(10,5))
plt.title("Hamle Sayısı ile Korelasyon")
plt.show()

## ===============================
## 6. BINARY CLASSIFICATION İÇİN HAZIRLIK
## ===============================
## Beraberlikleri çıkar
df_binary = df[df["winner"] != "draw"]

## Target encoding
df_binary = df_binary.copy()
df_binary["winner_encoded"] = df_binary["winner"].map({
    "white": 1,
    "black": 0
})

## Feature ve target
numeric_df_binary = df_binary.select_dtypes(include=np.number)

x = numeric_df_binary.drop("winner_encoded", axis=1).values
y = df_binary["winner_encoded"].values

## ===============================
## 7. TRAIN / TEST SPLIT + SCALE
## ===============================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    random_state=15
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

print(x_train.shape, x_test.shape)

## ===============================
## 8. TENSORFLOW MODEL
## ===============================
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

model = Sequential()

model.add(Dense(30, activation="relu"))
model.add(Dense(15, activation="relu"))
model.add(Dense(15, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    mode="min",
    patience=10,
    restore_best_weights=True
) ## Overfitting'i önlemek için erken durdurma

history= model.fit(
    x_train,
    y_train,
    epochs=300,
    validation_data=(x_test, y_test),
    callbacks=[early_stop],
    verbose=1
)
## ===============================
## 9. MODEL DEĞERLENDİRME
## ===============================
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print("Test Accuracy:", accuracy)

history_df = pd.DataFrame(history.history)
print(history_df.head())

plt.figure(figsize=(8,5))
plt.plot(history_df["loss"], label="Training Loss")
plt.plot(history_df["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Model Loss (Training vs Validation)")
plt.legend()
plt.show()

from sklearn.metrics import confusion_matrix, classification_report

y_pred = (model.predict(x_test) > 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sbn.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title("Confusion Matrix")
plt.show()

print(classification_report(y_test, y_pred))

## Sonuç:
## Model, test verisi üzerinde rastgele tahmine (%50) kıyasla
## anlamlı bir doğruluk elde etmiştir.
## Eğitim ve doğrulama kayıplarının benzer seyretmesi
## modelin genelleme yapabildiğini göstermektedir.











