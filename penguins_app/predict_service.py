import pandas as pd

especies = {0: 'Adelie', 1: 'Chinstrap', 2: 'Gentoo'}
numerical = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']


def predict_single(pinguino, dv, scaler, model):
    datos = pinguino.copy()
    valores_num = pd.DataFrame([[datos[col] for col in numerical]], columns=numerical)
    valores_esc = scaler.transform(valores_num)[0]
    for col, val in zip(numerical, valores_esc):
        datos[col] = float(val)

    x = dv.transform([datos])
    clase = int(model.predict(x)[0])
    return (clase, especies[clase])
