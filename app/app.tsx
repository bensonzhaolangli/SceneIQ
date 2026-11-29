import React from 'react';
import { HashRouter as Router, Routes } from 'react-router-dom';
import './styles/app.css';
import Layout from './components/Layout';

const App: React.FC = () => {
  return (
    <Router>
      <Layout>
        <Routes></Routes>
      </Layout>
    </Router>
  );
};

export default App;
