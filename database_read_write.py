import os
from sqlalchemy import Column, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()


class Sentence(Base):
    __tablename__ = 'SENTENCE'
    id = Column(Integer, primary_key=True, autoincrement=True)
    book_id = Column(Integer, index=True, nullable=False)
    sentence = Column(String, nullable=False)


class Context(Base):
    __tablename__ = 'CONTEXT'
    id = Column(Integer, primary_key=True, autoincrement=True)
    sentence_id = Column(Integer, index=True, unique=True, nullable=False)
    context = Column(String, nullable=False)


def get_sqlite_session(db_name):
    os.makedirs('db', exist_ok=True)
    engine = create_engine(
        f'sqlite:///db/{db_name}.db',
        connect_args={'check_same_thread': False},
    )
    Base.metadata.create_all(engine)
    return Session(engine)
