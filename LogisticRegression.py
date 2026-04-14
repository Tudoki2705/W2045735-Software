import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

#Loads the dataset
data = pd.read_csv('data/2020-2021.csv')

#Sort by date
data['Date'] = pd.to_datetime(data['Date'], format='%d/%m/%Y')
data = data.sort_values('Date')

#Function to get team form
def getTeamForm(matches, team, isHome=True, games=5):
    if isHome:
        teamMatches = matches[matches['HomeTeam'] == team].tail(games) #Last 5 home games
        wins = sum(teamMatches['FTR'] == 'H') #Full time result
        goalsScored = teamMatches['FTHG'].mean() #Full time home goals
        goalsConceded = teamMatches['FTAG'].mean() #Full time away goals
        shotsAverage = teamMatches['HS'].mean() #Home shots
    else:
        teamMatches = matches[matches['AwayTeam'] == team].tail(games)
        wins = sum(teamMatches['FTR'] == 'A')
        goalsScored = teamMatches['FTAG'].mean()
        goalsConceded = teamMatches['FTHG'].mean()
        shotsAverage = teamMatches['AS'].mean()
    
    if len(teamMatches) < 3:
        return None
    
    return [wins, goalsScored, goalsConceded, shotsAverage]

features = [] #List of stats
results = [] #List of results

for i in range(len(data)):
    match = data.iloc[i] #Gets the entire row (match)
    previous = data.iloc[:i] #Gets all the previous rows except the current row
    
    if len(previous) < 10:
        #if len(previous == 8): technically it works because it displays an error since it doesn't get to the homeStats
           # if homeStats is None:
               # print("No home stats available")
        continue
    
    #if len(previous) == 15: Testing the previous
    #    print(previous)

    
    #Finds the stats of the home and away team for their last few games using the get team form functionz
    homeStats = getTeamForm(previous, match['HomeTeam'], isHome=True)
    awayStats = getTeamForm(previous, match['AwayTeam'], isHome=False)
    
    if homeStats is None or awayStats is None:
        continue
    
    features.append(homeStats + awayStats) #Gets the stats of both home and away
    results.append(match['FTR']) #Collects the result of the game to find the correlations in the wins

#Converts the arrays for the AI to use
X = np.array(features)
yLabels = np.array(results)

print("Total matches: " + str(len(X)))

#Changes string to integer by getting all the different results ("H","A","D") and changing it to a number so that AI can understand
labelEncoder = LabelEncoder()
y = labelEncoder.fit_transform(yLabels)

#Randomises the list and then splits the data into which matches to train and to test
xTrain, xTest, yTrain, yTest = train_test_split(X, y, test_size=0.2, random_state=67)

print("Training samples: " + str(len(xTrain)))
print("Test samples: "+ str(len(xTest)))

#Makes sure all the stats have the same weight and the bigger ones don't influence the stats more than the others
scaler = StandardScaler()
xTrainScaled = scaler.fit_transform(xTrain)
xTestScaled = scaler.transform(xTest)
#print(str(xTrainScaled))
#print(str(xTestScaled))

#Trains the model and find the patterns
print("Training model")
model = LogisticRegression(max_iter=1000, random_state=67)
model.fit(xTrainScaled, yTrain)

#Tests the model using the 20% left for testing and then compares it with the actual results
yPredict = model.predict(xTestScaled)
accuracy = accuracy_score(yTest, yPredict)

print("Accuracy: "+ str(accuracy *100) + "%")
print("Classification report")
decodeHDA = labelEncoder.inverse_transform([0,1,2])
#print(decodeHDA)
print(classification_report(yTest, yPredict, target_names = decodeHDA))

print("Confusion Matrix: ")
print(confusion_matrix(yTest, yPredict))

#creates a folder to store the model
print("Saving the model")
os.makedirs('models', exist_ok=True)

#creates files that saves invdividual object in binary (model,mean stats,"H|D|A")
with open('models/LRmodel.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('models/LRscaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('models/LRlabelEncoder.pkl', 'wb') as f:
    pickle.dump(labelEncoder, f)
