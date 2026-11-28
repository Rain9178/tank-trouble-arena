"""Local, casual Elo: humans and AI versions in one table, no account service."""
from contextlib import closing, contextmanager
from pathlib import Path
import math
import sqlite3
import time
import uuid


class LocalLeaderboard:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with closing(self.connect()) as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS participants(
              id TEXT PRIMARY KEY,nickname TEXT NOT NULL,kind TEXT NOT NULL,model_id TEXT,
              rating REAL NOT NULL DEFAULT 1000,games INTEGER NOT NULL DEFAULT 0,
              wins INTEGER NOT NULL DEFAULT 0,losses INTEGER NOT NULL DEFAULT 0,draws INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS matches(
              match_key TEXT PRIMARY KEY,a TEXT NOT NULL,b TEXT NOT NULL,score REAL NOT NULL,
              replay TEXT,created REAL NOT NULL,delta REAL NOT NULL);
            ''')

    def connect(self):
        db=sqlite3.connect(self.path,timeout=3,isolation_level=None);db.row_factory=sqlite3.Row;return db

    @contextmanager
    def _write_transaction(self):
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            yield db

    @staticmethod
    def nickname(value):
        if not isinstance(value,str) or not value.strip() or len(value.strip())>40 or any(ord(c)<32 for c in value):raise ValueError('nickname must contain1–40 printable characters')
        return value.strip()

    def register(self,nickname,kind='human',model_id=None,participant_id=None):
        with self._write_transaction() as db:
            return self._register(db,nickname,kind,model_id,participant_id)

    def _register(self,db,nickname,kind='human',model_id=None,participant_id=None):
        nickname=self.nickname(nickname)
        if kind not in ('human','ai','builtin'):raise ValueError('invalid participant kind')
        if kind!='human' and (not isinstance(model_id,str) or not 0<len(model_id)<=256):raise ValueError('AI requires a model version identity')
        if kind=='human' and model_id is not None:raise ValueError('human participant cannot claim a model version')
        identity=participant_id or uuid.uuid4().hex
        if not isinstance(identity,str) or not 0<len(identity)<=128:raise ValueError('invalid participant identity')
        existing=db.execute('SELECT kind,model_id FROM participants WHERE id=?',(identity,)).fetchone()
        if existing:
            if (existing['kind'],existing['model_id'])!=(kind,model_id):raise ValueError('participant version identity is immutable')
            return identity
        db.execute('INSERT INTO participants(id,nickname,kind,model_id) VALUES(?,?,?,?)',(identity,nickname,kind,model_id))
        return identity

    def rename(self,identity,nickname):
        nickname=self.nickname(nickname)
        with closing(self.connect()) as db:
            result=db.execute('UPDATE participants SET nickname=? WHERE id=?',(nickname,identity))
            if not result.rowcount:raise ValueError('unknown participant')

    def record(self,match_key,a,b,score,replay=None):
        with self._write_transaction() as db:
            return self._record(db,match_key,a,b,score,replay)

    def record_session(self, participant, opponent, rounds, replay=None):
        with self._write_transaction() as db:
            own = self._register(db, **participant)
            foe = self._register(db, **opponent)
            db.execute('UPDATE participants SET nickname=? WHERE id=?', (self.nickname(participant['nickname']), own))
            return sum(self._record(db, key, own, foe, score, replay) for key, score in rounds)

    @staticmethod
    def _record(db,match_key,a,b,score,replay):
        if type(score) not in (int,float) or not math.isfinite(score) or score not in (0,.5,1):raise ValueError('only settled win/draw/loss scores are allowed')
        if not isinstance(match_key,str) or not 0<len(match_key)<=256 or a==b:raise ValueError('invalid match identity')
        if replay is not None and (not isinstance(replay,str) or len(replay)>2048):raise ValueError('invalid replay reference')
        if a>b:a,b,score=b,a,1-score
        existing=db.execute('SELECT a,b,score FROM matches WHERE match_key=?',(match_key,)).fetchone()
        if existing:
            if (existing['a'],existing['b'],existing['score'])!=(a,b,score):raise ValueError('conflicting match identity')
            return False
        rows={row['id']:row for row in db.execute('SELECT id,rating FROM participants WHERE id IN (?,?)',(a,b))}
        if len(rows)!=2:raise ValueError('unknown match participant')
        gap=max(-10,min(10,(rows[b]['rating']-rows[a]['rating'])/400))
        delta=32*(score-1/(1+10**gap))
        for identity,points,change in ((a,score,delta),(b,1-score,-delta)):
            db.execute('UPDATE participants SET rating=rating+?,games=games+1,wins=wins+?,losses=losses+?,draws=draws+? WHERE id=?',
                       (change,int(points==1),int(points==0),int(points==.5),identity))
        db.execute('INSERT INTO matches VALUES(?,?,?,?,?,?,?)',(match_key,a,b,score,replay,time.time(),delta))
        return True

    def rankings(self):
        with closing(self.connect()) as db:
            rows=[dict(row) for row in db.execute('''SELECT p.*,
              (SELECT replay FROM matches m WHERE m.a=p.id OR m.b=p.id ORDER BY created DESC,match_key DESC LIMIT 1) AS latest_replay
              FROM participants p ORDER BY rating DESC,games DESC,id''')]
        for row in rows:row['provisional']=row['games']<20
        return rows
