import { useState } from 'react'
import { NavLink, useLocation, useNavigate } from 'react-router-dom'
import { useAuth } from '../auth/AuthContext'
import { PORTAL_SWITCH_PASSWORD, ROLES } from '../config/demoAuth'
import Icon from './Icon'

function Navbar({ showLinks = true }) {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const authority = pathname.startsWith('/authority')
  const base = authority ? '/authority' : '/organizer'
  const phase3EventId = pathname.match(/^\/organizer\/events\/(\d+)/)?.[1]
  const { logout, switchRole } = useAuth()
  const [switchOpen, setSwitchOpen] = useState(false)
  const [switchPassword, setSwitchPassword] = useState('')
  const [switchError, setSwitchError] = useState('')
  const targetRole = authority ? ROLES.ORGANIZER : ROLES.AUTHORITY

  const confirmPortalSwitch = (event) => {
    event.preventDefault()
    if (switchPassword !== PORTAL_SWITCH_PASSWORD) {
      setSwitchError('Incorrect portal password.')
      return
    }
    switchRole(targetRole)
    setSwitchOpen(false)
    setSwitchPassword('')
    setSwitchError('')
    navigate(authority ? '/organizer/dashboard' : '/authority/dashboard', { replace: true })
  }

  return (
    <nav className="navbar">
      <div
        className="brand"
        onClick={() => navigate('/')}
        role="button"
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.key === 'Enter') {
            navigate('/')
          }
        }}
      >
        <div className="brand-mark">
          <span></span>
          <span></span>
          <span></span>
        </div>

        <div>
          <h2>CrowdGuard</h2>
          <p>Safety intelligence</p>
        </div>
      </div>

      {phase3EventId && pathname.endsWith('/response-commander') && <div className="response-top-tabs"><NavLink to={`/organizer/events/${phase3EventId}/response-commander`} end>Response Commander</NavLink><NavLink to={`/organizer/events/${phase3EventId}/response-commander/communication-center`}>Communication Center</NavLink></div>}

      {showLinks && <div className="nav-links">
        <NavLink to={authority ? '/authority/dashboard' : '/organizer/dashboard'}>
          <Icon name="list" size={17} />
          <span>{authority ? 'Authority Dashboard' : 'Organizer Dashboard'}</span>
        </NavLink>

        {authority ? (
          <>
            <NavLink to={`${base}/events`}><Icon name="list" size={17} /><span>Submitted Events</span></NavLink>
            <NavLink to={`${base}/documents`}><Icon name="check" size={17} /><span>Document Review</span></NavLink>
          </>
        ) : (
          <>
            <NavLink to="/events/register"><Icon name="plus" size={17} /><span>Register Event</span></NavLink>
            <NavLink to="/events"><Icon name="list" size={17} /><span>My Events</span></NavLink>
            <NavLink to={`${base}/documents`}><Icon name="upload" size={17} /><span>Upload Documents</span></NavLink>
            <NavLink to={`${base}/application-status`}><Icon name="check" size={17} /><span>Track Status</span></NavLink>
            {phase3EventId && <NavLink to={`/organizer/events/${phase3EventId}/crowd-time-machine`}><Icon name="list" size={17} /><span>Crowd Time Machine</span></NavLink>}
            {phase3EventId && <NavLink to={`/organizer/events/${phase3EventId}/response-commander`}><Icon name="check" size={17} /><span>Response Commander</span></NavLink>}
            {phase3EventId && <NavLink to={`/organizer/events/${phase3EventId}/explainable-ai`}><Icon name="list" size={17} /><span>Explainable AI Assistant</span></NavLink>}
          </>
        )}

        <button className="nav-switch" type="button" onClick={() => { setSwitchOpen(true); setSwitchError(''); setSwitchPassword('') }}>
          <Icon name="list" size={17} /><span>Switch Portal</span>
        </button>
        <button className="nav-logout" type="button" onClick={() => { logout(); navigate('/login', { replace: true }) }}><Icon name="check" size={17} /><span>Log out</span></button>
      </div>}
      {switchOpen && <div className="portal-switch-backdrop" role="presentation" onClick={() => setSwitchOpen(false)}><form className="portal-switch-modal" role="dialog" aria-modal="true" onSubmit={confirmPortalSwitch} onClick={(event) => event.stopPropagation()}><span className="login-kicker">PORTAL ACCESS</span><h2>Switch to {authority ? 'Event Organizer' : 'Authority'}</h2><p>Enter the portal switch password to continue.</p><label htmlFor="portal-switch-password">Password</label><input id="portal-switch-password" autoFocus type="password" value={switchPassword} onChange={(event) => { setSwitchPassword(event.target.value); setSwitchError('') }} placeholder="Enter password" />{switchError && <div className="login-error" role="alert">{switchError}</div>}<div className="portal-switch-actions"><button type="button" onClick={() => setSwitchOpen(false)}>Cancel</button><button type="submit">Continue</button></div></form></div>}
    </nav>
  )
}

export default Navbar
