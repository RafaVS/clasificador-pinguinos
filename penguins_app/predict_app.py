import pickle
from flask import Flask, jsonify, request
from predict_service import predict_single

app = Flask('penguins-predict')

with open('models/lr_model.pck', 'rb') as f:
    dv_lr, scaler_lr, model_lr = pickle.load(f)

with open('models/svm_model.pck', 'rb') as f:
    dv_svm, scaler_svm, model_svm = pickle.load(f)

with open('models/dt_model.pck', 'rb') as f:
    dv_dt, scaler_dt, model_dt = pickle.load(f)

with open('models/knn_model.pck', 'rb') as f:
    dv_knn, scaler_knn, model_knn = pickle.load(f)


@app.route('/predict/lr', methods=['POST'])
def predict_lr():
    pinguino = request.get_json()
    codigo, especie = predict_single(pinguino, dv_lr, scaler_lr, model_lr)
    return jsonify({
        'modelo': 'regresion_logistica',
        'codigo': codigo,
        'especie': especie
    })


@app.route('/predict/svm', methods=['POST'])
def predict_svm():
    pinguino = request.get_json()
    codigo, especie = predict_single(pinguino, dv_svm, scaler_svm, model_svm)
    return jsonify({
        'modelo': 'svm',
        'codigo': codigo,
        'especie': especie
    })


@app.route('/predict/dt', methods=['POST'])
def predict_dt():
    pinguino = request.get_json()
    codigo, especie = predict_single(pinguino, dv_dt, scaler_dt, model_dt)
    return jsonify({
        'modelo': 'arbol_decision',
        'codigo': codigo,
        'especie': especie
    })


@app.route('/predict/knn', methods=['POST'])
def predict_knn():
    pinguino = request.get_json()
    codigo, especie = predict_single(pinguino, dv_knn, scaler_knn, model_knn)
    return jsonify({
        'modelo': 'knn',
        'codigo': codigo,
        'especie': especie
    })


if __name__ == '__main__':
    app.run(debug=True, port=8000)
