import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)

file = open('model.pkl', 'rb')
model = pickle.load(file)

def replace_values(lst, old_value, new_value):
    for i in range(len(lst)):
        if lst[i] == old_value:
            lst[i] = new_value

# model = pickle.load(open('stock_market.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict',methods=['POST'])
def predict():
    '''
    For rendering results on HTML GUI
    '''

    data = []
    for x in request.form.values():
        data.append(x)

    replace_values(data, 'no', 0)
    replace_values(data, 'yes', 1)

    int_features = [int(x) for x in data]
    final_features = [np.array(int_features)]
    prediction = model.predict(final_features)


    output = round(prediction[0], 2)
    if output == 0:
        return render_template('index.html', prediction_text='The patient is not suffering from Autism disorder')
    elif output == 1:
        return render_template('index.html', prediction_text='The patient is suffering from Autism disorder')

@app.route('/predict_api',methods=['POST'])
def predict_api():
    '''
    For direct API calls trought request
    '''
    data = request.get_json(force=True)
    prediction = model.predict([np.array(list(data.values()))])

    output = prediction[0]
    return jsonify(output)

if __name__ == "__main__":
    app.run(debug=True)