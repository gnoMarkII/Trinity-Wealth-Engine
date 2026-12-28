import { assetTypeLabel } from '../../lib/coop'

export const ASSET_CATEGORIES: Record<string, string> = {
  bank: 'บัญชีธนาคาร', deposit: 'เงินฝากประจำ / สลาก', home: 'บ้าน / ที่ดิน', car: 'รถ', other_asset: 'ทรัพย์สินอื่น',
}
export const DEBT_CATEGORIES: Record<string, string> = {
  home_loan: 'หนี้บ้าน', car_loan: 'หนี้รถ', card: 'บัตรเครดิต', coop_loan: 'เงินกู้สหกรณ์', other_debt: 'หนี้อื่น',
}
const NAMES: Record<string, string> = {
  Cash: 'เงินสดในพอร์ต', Stock: 'หุ้น', Fund: 'กองทุน', Gold: 'ทอง', Bond: 'ตราสารหนี้', PVD: 'กองทุนสำรองเลี้ยงชีพ',
  ...ASSET_CATEGORIES, ...DEBT_CATEGORIES,
}

export const typeName = (type: string): string => NAMES[type] ?? assetTypeLabel(type)
