import { Toaster } from 'react-hot-toast';
import Dashboard from './pages/Dashboard';
import './App.css';

function App() {
  return (
    <>
      <Toaster position="top-right" toastOptions={{ style: { background: '#15161A', color: '#F8F9FA', border: '1px solid #2A2B32' } }} />
      <Dashboard />
    </>
  );
}

export default App;
