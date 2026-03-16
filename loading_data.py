#loading data 
import pandas as pd

df=pd.read_csv('housepricedata.csv')
# print(df)


#converting dataframe in array
dataset=df.values

# print(dataset)

# splitting the data for training and testing and validation
X=dataset[:,:10]
y=dataset[:,10]

from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler()

X_scale=scaler.fit_transform(X)
# print(X_scale)


#split the data for training ,testing,validation

from sklearn.model_selection import train_test_split


X_train,X_test_and_val,y_train,y_test_and_val=train_test_split(X,y,test_size=0.30)


X_test,X_val,y_test,y_val=train_test_split(X_test_and_val,y_test_and_val,test_size=0.50)

# print(X_train,X_test,X_val,y_train,y_test,y_val)



# now neural architecture
from tensorflow import keras 
from keras.layers import Dense
from keras.models import Sequential


model=Sequential(
    [
        Dense(32,activation='relu',input_shape=(10,)),
        Dense(32,activation='relu'),
        Dense(1,activation='sigmoid'),  
    ]
)

model.compile(optimizer='sgd',
              loss='binary_crossentropy',
              metrics=['accuracy'])

hist=model.fit(X_train,y_train,batch_size=32,epochs=100,validation_data=(X_val,y_val))

print(model.evaluate(X_test,y_test)[1])
