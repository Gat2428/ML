import numpy as np
import pandas as pd
import csv
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.inference import VariableElimination

heartDisease = pd.read_csv('heart.csv')
heartDisease = heartDisease.replace('?', np.nan)
print('Sample instances from the dataset are given below')
print(heartDisease.head())

print('\nAttributes and Datatypes')
print(heartDisease.dtypes)

heartDisease['age']=pd.cut(
    heartDisease['age'],
    bins=3,
    labels=[0,1,2]
)

heartDisease['chol']=pd.cut(
    heartDisease['chol'],
    bins=3,
    labels=[0,1,2]
)

heartDisease['trestbps']=pd.cut(
    heartDisease['trestbps'],
    bins=3,
    labels=[0,1,2]
)

heartDisease=heartDisease.dropna()
heartDisease['age']=heartDisease['age'].astype(int)
heartDisease['chol']=heartDisease['chol'].astype(int)
heartDisease['trestbps']=heartDisease['trestbps'].astype(int)

model=DiscreteBayesianNetwork([
    ('age','target'),
    ('sex','target'),
    ('exang','target'),
    ('cp','target'),
    ('trestbps','target'),
    ('chol','target')
])
print('\n Learning CPD')
model.fit(heartDisease)

print('\n Inferencing with Bayesian Networks:')
HeartDiseasetest_infr=VariableElimination(model)

print('\n 1.Probability of heart disease again evidence=cp:2')
q1=HeartDiseasetest_infr.query(
    variables=['target'],
    evidence={'cp':2}
)
print(q1)

print('\n 2.Probability of heart disease again evidence=exang:1')
q2=HeartDiseasetest_infr.query(
    variables=['target'],
    evidence={'exang':1}
)
print(q2)
