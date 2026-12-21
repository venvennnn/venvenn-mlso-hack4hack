import numpy as np,pandas as pd
U='./'
tr=pd.read_csv(U+'train.csv');te=pd.read_csv(U+'test.csv')
pl=pd.read_csv(U+'players.csv').set_index('player_id')
ve=pd.read_csv(U+'venues.csv').set_index('venue_id')
L=['dot','double','extra','four','single','six','wicket']
tr['y']=pd.Categorical(tr.label,categories=L).codes
