import pandas as pd
import numpy as np

def tarih_duzelt(tarih_metni):
    #tarih kısmında türkçe aylar var, pandas bunu anlayamıyor, bu fonksiyon türkçe ayları ingilizceye çeviriyor
    parcalar = str(tarih_metni).lower().split() 
    
    gun = parcalar[0]
    ay = parcalar[1]
    yil = parcalar[2]
    
    if 'oca' in ay:   yeni_ay = 'January'
    elif 'ub' in ay:  yeni_ay = 'February'  
    elif 'mar' in ay: yeni_ay = 'March'
    elif 'nis' in ay: yeni_ay = 'April'
    elif 'ay' in ay:  yeni_ay = 'May'     
    elif 'haz' in ay: yeni_ay = 'June'
    elif 'tem' in ay: yeni_ay = 'July'
    elif 'us' in ay:  yeni_ay = 'August'   
    elif 'ey' in ay:  yeni_ay = 'September'
    elif 'eki' in ay: yeni_ay = 'October'
    elif 'kas' in ay: yeni_ay = 'November'
    elif 'ara' in ay: yeni_ay = 'December'
    else:             yeni_ay = ay          
    
    return f"{gun} {yeni_ay} {yil}"

def sayi_duzelt(deger):
    #sayıların içinde nokta ve virgül var, bu fonksiyon onları düzeltiyor
    deger = str(deger).strip()
    #6.406.40 = iki nokta vardı
    if deger.count('.') > 1:
        parcalar = deger.rsplit('.', 1)
        deger = parcalar[0].replace('.', '') + '.' + parcalar[1]
    
        return float(deger.replace(',', '.'))

def load_and_preprocess_data(filepath):
    #dataset yükleme kısmı, predict.py dosyasında çağırılırken filepath ekleneceği için boş bırakıldı.
    df = pd.read_csv(filepath, sep=';', encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    print(df.head())
    #sütunları ingilizceye ceviriyor
    df.rename(columns={
        'Tarih': 'Date', 
        'Acilis': 'Opening TL', 
        'Kapanis': 'Closing TL'
    }, inplace=True)
    
    #pandas tarihi anlayabilsin diye turkce ayları ingilizceye çevirdim
    df['Date'] = df['Date'].apply(tarih_duzelt)
    
    #tarih sütunu metin olarak kalmasın, datetime formatı olsun    
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    df['Opening TL'] = df['Opening TL'].apply(sayi_duzelt)
    df['Closing TL'] = df['Closing TL'].apply(sayi_duzelt)
    
    print(df.head())

    #eksik verileri dünün verileriyle doldurdum
    df.ffill(inplace=True)
    df['Target_Next_Close'] = df['Closing TL'].shift(-1)
    print(df.tail()) #son günün kapanış fiyatı olmadığı için NaN görünüyor
    #satırları ayırma
    predict_df = df.tail(1).copy()
    train_df = df.dropna().copy()
    
    #feature(X) ve hedef(y) belirleme
    features = ['Opening TL', 'Closing TL']
    X = train_df[features].values
    y = train_df['Target_Next_Close'].values
    
    #standardizasyon (kütüphanesiz)
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_scaled = (X - X_mean) / (X_std + 1e-8)
    
    X_latest_scaled = (predict_df[features].values - X_mean) / (X_std + 1e-8)
    
    return X_scaled, y, X_latest_scaled


class CustomLinearRegression:
    def __init__(self):
        self.weights = None

    def fit(self, X, y):
        X_b = np.c_[np.ones((X.shape[0], 1)), X] #bias terimi ekledik
        self.weights = np.linalg.pinv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)

    def predict(self, X):
        X_b = np.c_[np.ones((X.shape[0], 1)), X] 
        return X_b.dot(self.weights)
    
def train_model(X_train, y_train):
    model = CustomLinearRegression()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    mse = np.mean((predictions - y_test) ** 2)
    ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
    ss_residual = np.sum((y_test - predictions) ** 2)
    r2 = 1 - (ss_residual / ss_total)
    return mse, r2