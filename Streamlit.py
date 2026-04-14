import streamlit as st
import pandas as pd
import numpy as np
import pickle

#Loads the model and saves it in the memory
def load_model():
    with open('models/randomFmodel.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/randomFscaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/randomFlabelEncoder.pkl', 'rb') as f:
        labelEncoder = pickle.load(f)
    matches = pd.read_csv('data/2020-2021.csv')
    matches['Date'] = pd.to_datetime(matches['Date'], format='%d/%m/%Y')
    return model, scaler, labelEncoder, matches.sort_values('Date')

model, scaler, labelEncoder, matches = load_model()

#Get team stats
def getTeamForm(team, isHome=True):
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

print(str(model))
#UI
st.title(" Football Match Predictor ")
st.write("Student: Kevin Bui (w2045735)")

#Creates two set for home and away teams which are combined to allow for all teams to be selected and sorts it alphabetically
teams = sorted(set(matches['HomeTeam'].unique()) | set(matches['AwayTeam'].unique()))

#Dropdown for the home and away teams
col1, col2 = st.columns(2)
with col1:
    homeTeam = st.selectbox(" Home Team", teams)
with col2:
    awayTeam = st.selectbox(" Away Team", teams, index=1) #Prevents the starting teams from being arsenal vs arsenal for obvious reasons

if homeTeam == awayTeam:
    st.error("Can't select the same team")
    st.stop()  #Can't predict the same team

if st.button("Predict", type="primary", use_container_width=True):
    homeStats = getTeamForm(homeTeam, isHome=True)
    awayStats = getTeamForm(awayTeam, isHome=False)
    
    features = np.array([homeStats + awayStats])
    featuresScaled = scaler.transform(features)
    
    prediction = model.predict(featuresScaled)
    predictionResult = prediction[0]
    result = labelEncoder.inverse_transform([predictionResult])
    resultConvert = result[0] 
            
    if resultConvert == 'H':
        st.success('## '+ homeTeam +  " Win ")
    elif resultConvert == 'D':
        st.info("##  Draw")
    else:
        st.success('## ' + awayTeam + " Win")

    st.write("## Stats leading to the win: ")
    if resultConvert =="H":
        if homeStats[0] > awayStats[0]:
            st.write(homeTeam + " wins: " + str(homeStats[0]) + " vs " + awayTeam + " wins: " + str(awayStats[0]))
        if homeStats[1] > awayStats[1]:
            st.write(homeTeam + " average goals scored: " + str(homeStats[1]) + " vs " + awayTeam + " average goals scored: " + str(awayStats[1]))
        if homeStats[2] < awayStats[2]:
            st.write(homeTeam + " average goals conceded: " + str(homeStats[2]) + " vs " + awayTeam + " average goals conceded: " + str(awayStats[2]))
        if homeStats[3] > awayStats[3]:
            st.write(homeTeam + " average shots: " + str(homeStats[3]) + " vs " + awayTeam + " average shots: " + str(awayStats[3]))

    elif resultConvert =="A":
        if awayStats[0] > homeStats[0]:
            st.write(awayTeam + " wins: " + str(awayStats[0]) + " vs " + homeTeam + " wins: " + str(homeStats[0]))
        if awayStats[1] > homeStats[1]:
            st.write(awayTeam + " average goals scored: " + str(awayStats[1]) + " vs " + homeTeam + " average goals scored: " + str(homeStats[1]))
        if awayStats[2] < homeStats[2]:
            st.write(awayTeam + " average goals conceded: " + str(awayStats[2]) + " vs " + homeTeam + " average goals conceded: " + str(homeStats[2]))
        if awayStats[3] > homeStats[3]:
            st.write(awayTeam + " average shots: " + str(awayStats[3]) + " vs " + homeTeam + " average shots: " + str(homeStats[3]))