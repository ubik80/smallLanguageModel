import os

from sqlalchemy import Integer, String, create_engine
from sqlalchemy.orm import declarative_base, mapped_column, sessionmaker

from constants import DB_DIR

Base = declarative_base()


class Sentence(Base):
    __tablename__ = "SENTENCE"
    id = mapped_column(Integer, primary_key=True, autoincrement=True)
    book_id = mapped_column(Integer)
    sentence = mapped_column(String(1000))


class Context(Base):
    __tablename__ = "CONTEXT"
    id = mapped_column(Integer, primary_key=True, autoincrement=True)
    sentence_id = mapped_column(Integer)
    context = mapped_column(String(2000))


class QAPair(Base):
    __tablename__ = "QA_PAIR"
    id = mapped_column(Integer, primary_key=True, autoincrement=True)
    book_id = mapped_column(Integer)
    source_sentence_id = mapped_column(Integer)
    context = mapped_column(String(2500))
    question = mapped_column(String(500))
    answer = mapped_column(String(500))


def get_sqlite_session(db_name):
    os.makedirs(DB_DIR, exist_ok=True)
    engine = create_engine(f"sqlite:///{DB_DIR}/{db_name}.db")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    return session_factory()
