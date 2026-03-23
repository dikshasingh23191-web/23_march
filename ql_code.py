import numpy as np
import random
#states:0,1,2,3(2x2 grid)
#actions:0=up,1=down,2=left,3=right
q=np.zeros((4,4)) #q-table
alpha=0.1
gamma=0.9
epsilon=0.2
#reward function
def get_reward(state):
               if state==3: #goal state
                return 1
               return 0
#next state logic (simple)
def get_next_state(state,action):
       if action==3 and state<3:
               return state+1
       elif action==1 and state<2:
               return state+2
       return state
#training
for episode in range(1000):
        state=0
        while state !=3:
                #exploration vs exploitation
                if random.uniform(0,1)<epsilon:
                        action=random.randint(0,3)
                else:
                       action=np.argmax(q[state])
                next_state=get_next_state(state,action)
                reward=get_reward(next_state)
                #q_update
                q[state,action]=q[state,action]+alpha*(
                        reward+gamma*np.max(q[next_state])-q[state,action]
                )
                state=next_state
print("q-table:")
print(q)
