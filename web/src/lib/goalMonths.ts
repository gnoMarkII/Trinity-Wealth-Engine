/** Months left until a goal's deadline, counted as the backend counts them. */
export const monthsFromDays = (days: number) => Math.max(1, Math.ceil(days / 30.4375))
