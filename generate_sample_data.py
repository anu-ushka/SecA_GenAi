import pandas as pd
import numpy as np
import os

def generate_sample_csv(filepath):
    np.random.seed(42)
    n_students = 500
    
    data = {
        'StudentID': range(1001, 1001 + n_students),
        'MathScore': np.random.randint(40, 100, n_students),
        'ReadingScore': np.random.randint(40, 100, n_students),
        'WritingScore': np.random.randint(40, 100, n_students),
        'WklyStudyHours': np.random.randint(1, 30, n_students),
        'NrSiblings': np.random.randint(0, 5, n_students),
        'ParentEduc': np.random.choice(['High School', 'Associate Degree', 'Bachelor Degree', 'Master Degree', 'Some College'], n_students),
        'ParentMaritalStatus': np.random.choice(['Married', 'Single', 'Divorced', 'Widowed'], n_students),
        'PracticeSport': np.random.choice(['Regularly', 'Sometimes', 'Never'], n_students),
        'IsFirstChild': np.random.choice(['Yes', 'No'], n_students),
        'TransportMeans': np.random.choice(['School Bus', 'Private'], n_students)
    }
    
    df = pd.DataFrame(data)
    
    # Calculate performance score (composite target)
    df['StudentPerformanceScore'] = (df['MathScore'] * 0.4 + df['ReadingScore'] * 0.3 + df['WritingScore'] * 0.3).round(2)
    
    # Add some missing values for testing
    for col in ['WklyStudyHours', 'NrSiblings', 'ParentEduc']:
        df.loc[df.sample(frac=0.05).index, col] = np.nan
        
    df.to_csv(filepath, index=False)
    print(f"Sample data generated at {filepath}")

if __name__ == "__main__":
    os.makedirs('dataset', exist_ok=True)
    generate_sample_csv('dataset/student_performance.csv')
