-- Optional MySQL-style schema for future migration.
CREATE DATABASE IF NOT EXISTS smartcampus;
USE smartcampus;

CREATE TABLE IF NOT EXISTS users (
 id INT PRIMARY KEY AUTO_INCREMENT,
 full_name VARCHAR(150) NOT NULL,
 username VARCHAR(80) NOT NULL UNIQUE,
 email VARCHAR(150) NOT NULL UNIQUE,
 password VARCHAR(255) NOT NULL,
 role ENUM('admin','student') NOT NULL,
 created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS students (
 id INT PRIMARY KEY AUTO_INCREMENT,
 user_id INT UNIQUE,
 roll_number VARCHAR(50) NOT NULL UNIQUE,
 name VARCHAR(100) NOT NULL,
 email VARCHAR(150) UNIQUE NOT NULL,
 course VARCHAR(100) NOT NULL,
 department VARCHAR(100),
 year VARCHAR(30),
 division VARCHAR(10),
 attendance DECIMAL(5,2),
 internal_marks DECIMAL(5,2),
 assignment_completion DECIMAL(5,2),
 previous_marks DECIMAL(5,2),
 study_hours DECIMAL(5,2),
 FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS predictions (
 id INT PRIMARY KEY AUTO_INCREMENT,
 student_id INT,
 predicted_score DECIMAL(6,2),
 risk_level VARCHAR(30),
 recommendation TEXT,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 FOREIGN KEY(student_id) REFERENCES students(id)
);
