import pandas as pd
import numpy as np
import pickle

#Load the saved model
with open('models/randomFmodel.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/randomFscaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('models/randomFlabelEncoder.pkl', 'rb') as f:
    labelEncoder = pickle.load(f)

matches = pd.read_csv('data/2020-2021.csv')
matches['Date'] = pd.to_datetime(matches['Date'], format='%d/%m/%Y')
matches = matches.sort_values('Date')

#Get team stats
def getTeamStats(team, isHome=True):
    if isHome:
        teamMatches = matches[matches['HomeTeam'] == team].tail(5)
        wins = sum(teamMatches['FTR'] == 'H')
        goalsScored = teamMatches['FTHG'].mean()
        goalsConceded = teamMatches['FTAG'].mean()
        shotsAverage = teamMatches['HS'].mean()
    else:
        teamMatches = matches[matches['AwayTeam'] == team].tail(5)
        wins = sum(teamMatches['FTR'] == 'A')
        goalsScored = teamMatches['FTAG'].mean()
        goalsConceded = teamMatches['FTHG'].mean()
        shotsAverage = teamMatches['AS'].mean()
    
    return [wins, goalsScored, goalsConceded, shotsAverage]

#Predict match
def predict(homeTeam, awayTeam):
    homeStats = getTeamStats(homeTeam, isHome=True)
    awayStats = getTeamStats(awayTeam, isHome=False)
    
    features = np.array([homeStats + awayStats])
    featuresScaled = scaler.transform(features)
    
    #Predicts the result of the game and transforms it back to the original format (H|D|A)
    prediction = model.predict(featuresScaled)
    predictionResult = prediction[0]
    result = labelEncoder.inverse_transform([predictionResult])
    resultConvert = result[0] 
    
    if resultConvert == 'H':
        return homeTeam + " Win"
    elif resultConvert == 'D':
        return " Draw"
    else:
        return awayTeam +" Win"

#Example predictions
print(f"Liverpool vs Man United: " + predict("Liverpool", "Man United"))
print(f"Chelsea vs Arsenal: " + predict("Chelsea", "Arsenal"))
print(f"Man City vs Tottenham: " +predict("Man City", "Tottenham"))



