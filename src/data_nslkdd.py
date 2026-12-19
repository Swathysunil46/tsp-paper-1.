from pathlib import Path
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

NSL_COLUMNS=['duration','protocol_type','service','flag','src_bytes','dst_bytes','land','wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised','root_shell','su_attempted','num_root','num_file_creations','num_shells','num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count','srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count','dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate','dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate','dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate','label','difficulty']
ATTACKS={**dict.fromkeys('back land neptune pod smurf teardrop apache2 udpstorm processtable worm mailbomb'.split(),'DoS'),**dict.fromkeys('satan ipsweep nmap portsweep mscan saint'.split(),'Probe'),**dict.fromkeys('guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess snmpgetattack httptunnel sendmail named'.split(),'R2L'),**dict.fromkeys('buffer_overflow loadmodule rootkit perl sqlattack xterm ps'.split(),'U2R')}
def load_nslkdd(train_path, test_path):
    train=pd.read_csv(train_path,names=NSL_COLUMNS); test=pd.read_csv(test_path,names=NSL_COLUMNS)
    def prep(df):
        label=df.label.astype(str).str.strip().str.rstrip('.').str.lower()
        y=label.map(lambda z:'Normal' if z=='normal' else ATTACKS.get(z,'UNKNOWN'))
        if (y=='UNKNOWN').any(): raise ValueError(f"Unmapped NSL labels: {sorted(label[y=='UNKNOWN'].unique())}")
        return df.drop(columns=['label','difficulty']),y
    X,y=prep(train); Xt,yt=prep(test)
    cats=['protocol_type','service','flag']
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    enc.fit(X[cats]);
    def trans(frame):
        vals=enc.transform(frame[cats]); names=enc.get_feature_names_out(cats)
        out=pd.concat([frame.drop(columns=cats).reset_index(drop=True),pd.DataFrame(vals,columns=names)],axis=1)
        return out.astype('float32')
    order=['Normal','DoS','Probe','R2L','U2R']; mapping={v:i for i,v in enumerate(order)}
    return trans(X),y.map(mapping).to_numpy(),trans(Xt),yt.map(mapping).to_numpy(),list(trans(X).columns),{'categorical_features':cats,'attack_mapping':ATTACKS}
