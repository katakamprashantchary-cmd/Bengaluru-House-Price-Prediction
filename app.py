from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

pipeline = joblib.load('house_price_pipeline.pkl')


@app.route('/')
def home():

    preprocessor = pipeline.named_steps['preprocessor']

    encoder = preprocessor.named_transformers_['cat']

    locations = sorted(encoder.categories_[2])

    return render_template(
        'index.html',
        locations=locations
    )

@app.route('/predict', methods=['POST'])
def predict():

    print("PREDICT ROUTE CALLED!")

    total_sqft = float(request.form['total_sqft'])
    bhk = int(request.form['bhk'])
    bath = int(request.form['bath'])
    balcony = int(request.form['balcony'])

    area_type = request.form['area_type']
    availability_status = request.form['availability_status']
    location = request.form['location']

    input_data = pd.DataFrame([{
        'total_sqft': total_sqft,
        'bath': bath,
        'balcony': balcony,
        'bhk': bhk,
        'area_type': area_type,
        'availability_status': availability_status,
        'location': location
    }])

    prediction = pipeline.predict(input_data)

    predicted_price = round(prediction[0], 2)

    return render_template(
    'result.html',
    predicted_price=predicted_price
)


if __name__ == '__main__':
    app.run(debug=True)
