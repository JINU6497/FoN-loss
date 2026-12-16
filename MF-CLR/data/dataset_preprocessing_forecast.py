import pandas as pd
import numpy as np




def ETT_processing(file_name:str, OT_granu:str, input_df= None):
    
    # hourly to hourly daily weekly
    if file_name == "ETTh1" or file_name == "ETTh2" :
        assert OT_granu in ["hourly", "daily", "weekly"]
        if input_df is None :
            ett_df = pd.read_csv("../datasets/" + file_name + ".csv")
        else :
            ett_df = input_df.copy()
        for each_col in ett_df.columns.tolist() :
            if each_col in ["MUFL", "MULL"] :
                each_col_p = []
                each_col_v = ett_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 24 == 0 :
                        each_col_p.append(each_col_v[i])
                    else :
                        each_col_p.append(each_col_p[i - 1])
                ett_df[each_col] = each_col_p
            elif each_col in ["LUFL", "LULL"] :
                each_col_p = []
                each_col_v = ett_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 168 == 0 :
                        each_col_p.append(each_col_v[i])
                    else :
                        each_col_p.append(each_col_p[i - 1])
                ett_df[each_col] = each_col_p
            elif each_col == "OT" :
                if OT_granu == "hourly" : 
                    pass
                elif OT_granu == "daily" : 
                    each_col_p = []
                    each_col_v = ett_df[each_col].values
                    for i in range(each_col_v.shape[0]):
                        if i % 24 == 0 :
                            each_col_p.append(each_col_v[i])
                        else :
                            each_col_p.append(each_col_p[i - 1])
                    ett_df[each_col] = each_col_p
                elif OT_granu == "weekly" : 
                    each_col_p = []
                    each_col_v = ett_df[each_col].values
                    for i in range(each_col_v.shape[0]):
                        if i % 168 == 0 :
                            each_col_p.append(each_col_v[i])
                        else :
                            each_col_p.append(each_col_p[i - 1])
                    ett_df[each_col] = each_col_p
    
    # quarterly to quarterly hourly daily
    elif file_name == "ETTm1" or file_name == "ETTm2" :
        assert OT_granu in ["quarterly", "hourly", "daily"]
        if input_df is None :
            breakpoint()
            ett_df = pd.read_csv("../datasets/" + file_name + ".csv")
        else :
            ett_df = input_df.copy()
        for each_col in ett_df.columns.tolist() :
            if each_col in ["MUFL", "MULL"] :
                each_col_p = []
                each_col_v = ett_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 4 == 0 :
                        each_col_p.append(each_col_v[i])
                    else :
                        each_col_p.append(each_col_p[i - 1])
                ett_df[each_col] = each_col_p
            elif each_col in ["LUFL", "LULL"] :
                each_col_p = []
                each_col_v = ett_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 96 == 0 :
                        each_col_p.append(each_col_v[i])
                    else :
                        each_col_p.append(each_col_p[i - 1])
                ett_df[each_col] = each_col_p
            elif each_col == "OT" :
                if OT_granu == "quarterly" : 
                    pass
                elif OT_granu == "hourly" : 
                    each_col_p = []
                    each_col_v = ett_df[each_col].values
                    for i in range(each_col_v.shape[0]):
                        if i % 4 == 0 :
                            each_col_p.append(each_col_v[i])
                        else :
                            each_col_p.append(each_col_p[i - 1])
                    ett_df[each_col] = each_col_p
                elif OT_granu == "daily" : 
                    each_col_p = []
                    each_col_v = ett_df[each_col].values
                    for i in range(each_col_v.shape[0]):
                        if i % 96 == 0 :
                            each_col_p.append(each_col_v[i])
                        else :
                            each_col_p.append(each_col_p[i - 1])
                    ett_df[each_col] = each_col_p
    
    return ett_df




def WTH_processing(file_name, target_granu: str, target_col: str = "DryBulbCelsius", input_df=None):
    """
    Informer Weather (WTH) dataset, returned without preprocessing.

    file_name, target_granu, target_col: unused (kept for the common interface)
    input_df: optional DataFrame to use instead of reading the file
    """
    if input_df is None:
        weather_df = pd.read_csv("../datasets/" + "WTH" + ".csv")
    else:
        weather_df = input_df.copy()
    
    return weather_df

# every hour to hourly and daily
def traffic_processing(file_name, OT_granu:str, input_df= None):
    assert OT_granu in ["hourly", "daily"]
    if input_df is None :
        traffic_df = pd.read_csv("../datasets/" + file_name + ".csv")
    else : 
        traffic_df = input_df.copy()
    col_list = traffic_df.columns.tolist()
    for col_idx in range(401, traffic_df.shape[1] - 1):
        each_col = col_list[col_idx]
        each_col_p = []
        each_col_v = traffic_df[each_col].values
        for i in range(each_col_v.shape[0]):
            if i % 24 == 0 :
                each_col_p.append(np.mean(each_col_v[i : i + 24]))
            else :
                each_col_p.append(each_col_p[i - 1])
        traffic_df[each_col] = each_col_p
    if OT_granu == "hourly" :
        pass
    elif OT_granu == "daily" :
        each_col_p = []
        each_col_v = traffic_df["OT"].values
        for i in range(each_col_v.shape[0]):
            if i % 24 == 0 :
                each_col_p.append(np.mean(each_col_v[i : i + 24]))
            else :
                each_col_p.append(each_col_p[i - 1])
        traffic_df["OT"] = each_col_p
    return traffic_df


# Exchange rate processing - daily to daily, weekly, and monthly
def exchange_processing(file_name, OT_granu:str, input_df=None):
    assert OT_granu in ["daily", "weekly", "monthly"]
    if input_df is None:
        exchange_df = pd.read_csv("../datasets/" + file_name + ".csv")
    else:
        exchange_df = input_df.copy()
        
    for each_col in exchange_df.columns.tolist():
        if each_col == "date":
            pass
        elif each_col in ["AUD", "GBP", "CAD", "CHF"]:  # Major currencies group
            if OT_granu == "daily":
                pass  # Keep daily values as is
            elif OT_granu == "weekly":
                each_col_p = []
                each_col_v = exchange_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 7 == 0:
                        # Use mean for aggregation
                        each_col_p.append(np.mean(each_col_v[i : min(i + 7, len(each_col_v))]))
                    else:
                        each_col_p.append(each_col_p[i - 1])
                exchange_df[each_col] = each_col_p
            elif OT_granu == "monthly":
                each_col_p = []
                each_col_v = exchange_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 30 == 0:
                        # Use mean for aggregation
                        each_col_p.append(np.mean(each_col_v[i : min(i + 30, len(each_col_v))]))
                    else:
                        each_col_p.append(each_col_p[i - 1])
                exchange_df[each_col] = each_col_p
        elif each_col in ["CNY", "JPY", "NZD", "SGD"]:  # Asian-Pacific currencies group
            if OT_granu == "daily":
                pass  # Keep daily values as is
            elif OT_granu == "weekly":
                each_col_p = []
                each_col_v = exchange_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 7 == 0:
                        each_col_p.append(each_col_v[i])  # Use first value
                    else:
                        each_col_p.append(each_col_p[i - 1])
                exchange_df[each_col] = each_col_p
            elif OT_granu == "monthly":
                each_col_p = []
                each_col_v = exchange_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 30 == 0:
                        each_col_p.append(each_col_v[i])  # Use first value
                    else:
                        each_col_p.append(each_col_p[i - 1])
                exchange_df[each_col] = each_col_p
        elif each_col == "OT":
            if OT_granu == "daily":
                pass
            elif OT_granu == "weekly":
                each_col_p = []
                each_col_v = exchange_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 7 == 0:
                        each_col_p.append(np.mean(each_col_v[i : min(i + 7, len(each_col_v))]))
                    else:
                        each_col_p.append(each_col_p[i - 1])
                exchange_df[each_col] = each_col_p
            elif OT_granu == "monthly":
                each_col_p = []
                each_col_v = exchange_df[each_col].values
                for i in range(each_col_v.shape[0]):
                    if i % 30 == 0:
                        each_col_p.append(np.mean(each_col_v[i : min(i + 30, len(each_col_v))]))
                    else:
                        each_col_p.append(each_col_p[i - 1])
                exchange_df[each_col] = each_col_p
        else:
            print(each_col)    
    return exchange_df
