import os
from sqlalchemy import Column, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, mapped_column, relationship

Base = declarative_base()


class Sentence(Base):
    __tablename__ = 'SENTENCE'
    id = Column(Integer, primary_key=True, autoincrement=True)
    sentence = Column(String)
    context = relationship('Context', back_populates='sentence', uselist=False)


class Context(Base):
    __tablename__ = 'CONTEXT'
    id = Column(Integer, primary_key=True, autoincrement=True)
    context = Column(String)
    sentence_id = mapped_column(ForeignKey('SENTENCE.id'))
    sentence = relationship('Sentence', back_populates='context')


def get_sqlite_session(db_name):
    os.makedirs('db', exist_ok=True)
    engine = create_engine(
        f'sqlite:///db/{db_name}.db',
        connect_args={'check_same_thread': False},
    )
    Base.metadata.create_all(engine)
    return Session(engine)
