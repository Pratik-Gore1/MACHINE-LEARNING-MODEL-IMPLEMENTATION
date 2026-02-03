# MACHINE-LEARNING-MODEL-IMPLEMENTATION

*COMPANY*: CODTECH IT SOLUTIONS

*NAME*: PRATIK GORE

*INTERN ID*: CTIS3274

*DOMAIN*: PYTHON PROGRAMMING

*DURATION*: 4 WEEKS

*MENTOR*: NEELA SANTOSH

Machine Learning Model Implementation – Spam Detection
This project is developed as part of the internship program and focuses on implementing a machine learning model using Python and Scikit-learn to classify messages as spam or non spam. The goal of this task is to demonstrate how predictive models can be built, trained, and evaluated using real world data.

The system uses a dataset containing SMS messages labeled either as spam or normal messages. The program begins by loading the dataset and preparing it for training. Since machine learning models cannot understand raw text directly, the messages are converted into numerical form using TF-IDF vectorization. This technique transforms text into numbers based on word importance, allowing the model to recognize patterns in messages.

The dataset is then divided into two parts. One portion is used for training the model, while the remaining data is reserved for testing its performance. This ensures that the evaluation is done on unseen data, providing a realistic measure of accuracy.

A Multinomial Naive Bayes algorithm is used to train the model because it is efficient and performs well for text classification tasks such as spam detection. After training, the model predicts whether messages in the testing dataset are spam or not.

The program then evaluates model performance using metrics such as accuracy score, precision, recall, and F1-score. A confusion matrix is also generated to visually represent how many predictions were correct or incorrect. These evaluation steps help in understanding how well the model performs in real scenarios.

Additionally, the script allows users to test custom messages, enabling practical interaction with the trained model.

This project demonstrates important machine learning workflow steps including data preprocessing, feature extraction, model training, prediction, and evaluation. The final outcome is a functional spam detection system that can effectively classify incoming messages.

The implementation showcases the practical use of machine learning techniques and provides a strong foundation for further improvements such as model optimization, larger datasets, or deployment into real applications.
# OUTPUT

<img width="1919" height="1079" alt="Image" src="https://github.com/user-attachments/assets/4d88c7e0-44dd-48c0-b4a2-867e6140802c" />
